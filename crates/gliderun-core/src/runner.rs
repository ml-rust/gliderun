//! End-to-end multi-turn execution loop connecting voice, instant commands,
//! `axp-cu` vision + accessibility observation, pluggable planners, and the safety gate.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use axp_cu::reactive::{
    ActionCandidate, ActionPolicy, CandidateAction, CandidateSource, ExecutionTier, OcrEngine,
    PolicyState, QppOcrConfig, QppOcrEngine, QppOcrTier, RegionKind, SceneConfig, SceneInput,
    TieredConfig, TieredController, TieredOutcome, TrajectoryRecord, analyze_scene,
    candidates_from_a11y,
};
use axp_cu::{
    A11yFilter, A11yReader, A11ySnapshot, CompactA11ySnapshot, CoordSpace, InputInjector,
    PatchVerifyConfig, PostActionCheck, RawFrame, ScreenCapture, TakeoverConfig,
    UserTakeoverMonitor, WindowInfo, WindowManager, compact_a11y_snapshot, verify_patch,
};
use base64::Engine;
use serde::{Deserialize, Serialize};

use crate::action::{Action, AnnotationShape};
use crate::backend::DesktopBackend;
use crate::config::{ActionSpeed, CdpConfig, System1Config};
use crate::error::{GlideError, GlideResult};
use crate::execution::{
    ActionExecutor, ActionOutcome, ActionProposal, DEFAULT_LEASE_TIMEOUT, ExecutionPolicyInput,
    Preconditions, ProposalOrigin,
};
use crate::memory::{TrajectoryLogger, candidate_to_actions_for_display};
use crate::perception::{
    CompositeMonitorLayout, CoordTransform, MultiSurfaceEntry, MultiSurfaceLayout, SurfaceKind,
    classify_relative_position, compute_structural_hash, decode_screenshot_to_raw_frame,
    detect_foreground_modal_bounds, resolve_target_info_with_ocr_and_focused, stitch_monitors,
    translate_action_from_multi_surface,
};
use crate::provider::{Observation, ObservationFrame, PlanContext, PlannerRegistry, ProviderSpec};
use crate::router::{RouteTier, classify_intent};
use crate::safety::{
    RiskLevel, SafetyBlockKind, SafetyContext, SafetyDecision, SemanticSafetyJudge, evaluate_action,
};
use crate::screen_hub::WarmScreenHub;
use crate::state::{
    JournalEntry, RecoveryLevel, RunPhase, RunState, StepOutcomeKind, format_action_dsl,
    format_action_human,
};
use crate::supervisor::{RecoveryEngine, SupervisorOutcome, SupervisorStepInput};
use crate::system1::{CompositeSystem1Policy, System1TurnContext, extract_prompt_type_payload};
use crate::task_runtime::DesktopControlLease;
use crate::trace::{TraceBus, TraceEvent, now_timestamp_ms};
use crate::voice::{TranscribeRequest, VoiceRegistry};

/// Controls how actions execute after passing the safety gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMode {
    /// Plan and evaluate actions without injecting OS events (stops after turn 1).
    DryRun,
    /// Execute `Safe` actions immediately; pause on `Confirm` actions.
    Confirm,
    /// Read-only visual coaching mode: emits annotations and blocks all desktop mutations.
    Guide,
    /// Execute both `Safe` and `Confirm` actions (`Blocked` actions are still refused).
    Live,
}

/// Timeout for accessibility tree reads (`read_a11y`, `read_a11y_for_window`).
pub const A11Y_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(2500);

/// Timeout for single focused-node accessibility probes (`focused_node`).
pub const FOCUSED_NODE_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(500);

/// Optional guard invoked around direct observation captures so overlay windows
/// (such as annotations) can be temporarily hidden on compositors that lack content protection.
pub trait CaptureVisibilityGuard: Send + Sync {
    fn before_observation_capture(&self) -> axp_cu::BoxFuture<'_, ()>;
    fn after_observation_capture(&self) -> axp_cu::BoxFuture<'_, ()>;
    fn should_bypass_warm_cache(&self) -> bool {
        false
    }
}

/// Decision returned by a [`ConfirmHandler`] for a `Confirm`-risk action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfirmDecision {
    /// Execute this action.
    Approve,
    /// Skip this action without aborting the run.
    Deny,
    /// Execute this action and automatically approve all remaining `Confirm` actions in this run.
    ApproveAll,
}

/// Request payload passed to [`ConfirmHandler::confirm`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfirmRequest {
    pub id: String,
    pub turn: usize,
    pub action: Action,
    pub description: String,
    pub safety: SafetyDecision,
}

/// Interactive confirmation callback for `ExecutionMode::Confirm`.
pub trait ConfirmHandler: Send + Sync {
    fn confirm<'a>(
        &'a self,
        req: &'a ConfirmRequest,
    ) -> axp_cu::BoxFuture<'a, GlideResult<ConfirmDecision>>;
}

/// Request payload passed to [`AskUserHandler::ask_user`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskUserRequest {
    pub id: String,
    pub question: String,
    pub diagnosis: Option<String>,
    pub turn: usize,
}

/// User response to an [`AskUserRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AskUserReply {
    Reply { text: String },
    ResumedAfterManualAction,
    Cancel,
}

/// Interactive callback for `Action::AskUser` and L3 supervisor escalations.
pub trait AskUserHandler: Send + Sync {
    fn ask_user<'a>(
        &'a self,
        req: &'a AskUserRequest,
    ) -> axp_cu::BoxFuture<'a, GlideResult<AskUserReply>>;

    /// Optional synchronous cleanup hook invoked when `ask_user` times out.
    fn on_timeout(&self, _id: &str) {}
}

/// Sentinel monitor ID indicating all monitors stitched into a composite frame.
pub const ALL_MONITORS_SENTINEL: &str = "__all__";

/// Execution scope controlling whether the runner operates on the full desktop,
/// all stitched monitors, a specific monitor, or a pinned background window.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ExecutionScope {
    /// Default full-desktop foreground execution.
    #[default]
    FullDesktop,
    /// All monitors stitched into a single composite frame.
    AllMonitors,
    /// Execution scoped to a single named monitor.
    Monitor { monitor_id: String },
    /// Execution scoped to an explicit subset of `2..N` monitors.
    Monitors { monitor_ids: Vec<String> },
    /// Pinned background window execution with strict identity verification.
    BackgroundWindow {
        window_id: String,
        pid: u32,
        process_start_time_ms: Option<u64>,
        allow_focus_fallback: bool,
    },
    /// Pinned multi-window execution across `2..K` selected windows.
    Windows {
        windows: Vec<PinnedWindowTarget>,
        allow_focus_fallback: bool,
    },
}

/// Identity-pinned window target inside [`ExecutionScope::Windows`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedWindowTarget {
    pub window_id: String,
    pub pid: u32,
    #[serde(default)]
    pub process_start_time_ms: Option<u64>,
}

/// Normalizes `(scope, monitor_id)` so `ALL_MONITORS_SENTINEL` / `"all"` map to
/// [`ExecutionScope::AllMonitors`], explicit monitor IDs stay consistent with scope, and
/// `Monitors`/`Windows` are deduplicated preserving order before `0`/`1` checks.
#[must_use]
pub fn normalize_scope_and_monitor(
    scope: ExecutionScope,
    monitor_id: Option<String>,
) -> (ExecutionScope, Option<String>) {
    let trimmed = monitor_id
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    match scope {
        ExecutionScope::BackgroundWindow { .. } => (scope, None),
        ExecutionScope::AllMonitors => (ExecutionScope::AllMonitors, None),
        ExecutionScope::Monitor { monitor_id: mid } => {
            if mid.eq_ignore_ascii_case(ALL_MONITORS_SENTINEL) || mid.eq_ignore_ascii_case("all") {
                (ExecutionScope::AllMonitors, None)
            } else {
                (
                    ExecutionScope::Monitor {
                        monitor_id: mid.clone(),
                    },
                    Some(mid),
                )
            }
        }
        ExecutionScope::Monitors { monitor_ids } => {
            let mut deduped: Vec<String> = Vec::new();
            for raw in monitor_ids {
                let id = raw.trim();
                if id.is_empty() {
                    continue;
                }
                if id.eq_ignore_ascii_case(ALL_MONITORS_SENTINEL) || id.eq_ignore_ascii_case("all")
                {
                    return (ExecutionScope::AllMonitors, None);
                }
                if !deduped.iter().any(|existing| existing == id) {
                    deduped.push(id.to_string());
                }
            }
            match deduped.len() {
                0 => (ExecutionScope::FullDesktop, None),
                1 => {
                    let only = deduped.pop().unwrap_or_default();
                    (
                        ExecutionScope::Monitor {
                            monitor_id: only.clone(),
                        },
                        Some(only),
                    )
                }
                _ => (
                    ExecutionScope::Monitors {
                        monitor_ids: deduped,
                    },
                    None,
                ),
            }
        }
        ExecutionScope::Windows {
            windows,
            allow_focus_fallback,
        } => {
            let mut deduped: Vec<PinnedWindowTarget> = Vec::new();
            for w in windows {
                let wid = w.window_id.trim();
                if wid.is_empty() {
                    continue;
                }
                if !deduped
                    .iter()
                    .any(|existing| existing.window_id.eq_ignore_ascii_case(wid))
                {
                    deduped.push(PinnedWindowTarget {
                        window_id: wid.to_string(),
                        pid: w.pid,
                        process_start_time_ms: w.process_start_time_ms,
                    });
                }
            }
            match deduped.len() {
                0 => (ExecutionScope::FullDesktop, None),
                1 => {
                    let only = deduped.pop().expect("len == 1");
                    (
                        ExecutionScope::BackgroundWindow {
                            window_id: only.window_id,
                            pid: only.pid,
                            process_start_time_ms: only.process_start_time_ms,
                            allow_focus_fallback,
                        },
                        None,
                    )
                }
                _ => (
                    ExecutionScope::Windows {
                        windows: deduped,
                        allow_focus_fallback,
                    },
                    None,
                ),
            }
        }
        ExecutionScope::FullDesktop => match trimmed {
            Some(mid)
                if mid.eq_ignore_ascii_case(ALL_MONITORS_SENTINEL)
                    || mid.eq_ignore_ascii_case("all") =>
            {
                (ExecutionScope::AllMonitors, None)
            }
            Some(mid) => (
                ExecutionScope::Monitor {
                    monitor_id: mid.clone(),
                },
                Some(mid),
            ),
            None => (ExecutionScope::FullDesktop, None),
        },
    }
}

/// Returns `true` when the single-monitor [`WarmScreenHub`] may be used for this scope/monitor.
#[must_use]
pub fn is_single_monitor_hub_eligible(scope: &ExecutionScope, monitor_id: Option<&str>) -> bool {
    matches!(scope, ExecutionScope::FullDesktop) && monitor_id.is_none_or(|s| s.trim().is_empty())
}

/// Captures a selected subset of monitors and stitches them into a composite frame.
/// Tries `capture_monitor_raw` first and falls back to `capture_monitor` + PNG decoding.
pub async fn capture_monitors_subset_composite(
    backend: &DesktopBackend,
    monitors: &[axp_cu::MonitorInfo],
    max_dim: u32,
) -> GlideResult<(RawFrame, CompositeMonitorLayout)> {
    if monitors.is_empty() {
        return Err(GlideError::Provider("no monitors to stitch".into()));
    }
    let mut frames = Vec::with_capacity(monitors.len());
    for mon in monitors {
        let raw = match backend.capture_monitor_raw(&mon.id).await {
            Ok(Some(frame)) => frame,
            _ => {
                let shot = backend.capture_monitor(&mon.id).await.map_err(|e| {
                    GlideError::Backend(axp_cu::CuError::Backend(format!(
                        "failed to capture monitor `{}`: {e}",
                        mon.id
                    )))
                })?;
                decode_screenshot_to_raw_frame(&shot)?
            }
        };
        frames.push((mon.clone(), raw));
    }
    stitch_monitors(&frames, max_dim)
}

/// Captures every monitor in `backend.list_monitors()` and stitches them into a composite frame.
/// Tries `capture_monitor_raw` first and falls back to `capture_monitor` + PNG decoding.
pub async fn capture_all_monitors_composite(
    backend: &DesktopBackend,
    max_dim: u32,
) -> GlideResult<(RawFrame, CompositeMonitorLayout)> {
    let monitors = backend.list_monitors().await.map_err(|e| {
        GlideError::Backend(axp_cu::CuError::Backend(format!(
            "failed to list monitors: {e}"
        )))
    })?;
    capture_monitors_subset_composite(backend, &monitors, max_dim).await
}

fn extract_action_surface_ref(action: &Action) -> Option<&str> {
    match action {
        Action::Click { surface, .. }
        | Action::Scroll { surface, .. }
        | Action::Annotate { surface, .. } => surface.as_deref(),
        Action::Drag { from_surface, .. } => from_surface.as_deref(),
        _ => None,
    }
}

fn translate_action_from_composite(layout: &CompositeMonitorLayout, action: Action) -> Action {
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
            let (dx, dy) = layout.composite_px_to_desktop_input(f64::from(x), f64::from(y));
            Action::Scroll {
                x: dx,
                y: dy,
                clicks,
                surface: None,
            }
        }
        Action::Annotate { .. } => layout.composite_annotate_to_desktop_input(&action),
        other => other,
    }
}

/// Resolves a `window_id` via `backend.list_windows()` into a pinned [`ExecutionScope::BackgroundWindow`].
pub async fn resolve_background_window_scope(
    backend: &DesktopBackend,
    window_id: &str,
    allow_focus_fallback: bool,
) -> GlideResult<ExecutionScope> {
    let windows = backend.list_windows().await.map_err(|e| {
        GlideError::Backend(axp_cu::CuError::Backend(format!(
            "failed to list windows for scope resolution: {e}"
        )))
    })?;
    let matched = windows
        .into_iter()
        .find(|w| {
            w.window_id
                .as_deref()
                .is_some_and(|id| axp_cu::window_id_matches(id, window_id))
        })
        .ok_or_else(|| {
            GlideError::Backend(axp_cu::CuError::Backend(format!(
                "window `{window_id}` not found"
            )))
        })?;
    let pid = matched.pid.ok_or_else(|| {
        GlideError::Backend(axp_cu::CuError::Backend(format!(
            "window `{window_id}` is missing pid; refusing to pin background scope"
        )))
    })?;
    Ok(ExecutionScope::BackgroundWindow {
        window_id: matched.window_id.unwrap_or_else(|| window_id.to_string()),
        pid,
        process_start_time_ms: matched.process_start_time_ms,
        allow_focus_fallback,
    })
}

/// Fail-closed verification that the pinned background window still exists with the exact
/// same `window_id` (via [`axp_cu::window_id_matches`]), `pid`, and `process_start_time_ms`.
pub async fn verify_pinned_window(
    backend: &DesktopBackend,
    scope: &ExecutionScope,
) -> GlideResult<Option<WindowInfo>> {
    let ExecutionScope::BackgroundWindow {
        window_id,
        pid,
        process_start_time_ms,
        ..
    } = scope
    else {
        return Ok(None);
    };
    let windows = backend.list_windows().await.map_err(|e| {
        GlideError::Backend(axp_cu::CuError::Backend(format!(
            "failed to list windows while verifying pin: {e}"
        )))
    })?;
    let matched = windows
        .into_iter()
        .find(|w| {
            w.window_id
                .as_deref()
                .is_some_and(|id| axp_cu::window_id_matches(id, window_id))
        })
        .ok_or_else(|| {
            GlideError::Backend(axp_cu::CuError::Backend(format!(
                "pinned window `{window_id}` is no longer present"
            )))
        })?;
    if matched.pid != Some(*pid) {
        return Err(GlideError::Backend(axp_cu::CuError::Backend(format!(
            "pinned window `{window_id}` pid changed (expected {pid}, got {:?})",
            matched.pid
        ))));
    }
    if let Some(expected_start) = process_start_time_ms
        && matched.process_start_time_ms != Some(*expected_start)
    {
        return Err(GlideError::Backend(axp_cu::CuError::Backend(format!(
            "pinned window `{window_id}` process_start_time_ms mismatch (expected {expected_start}, got {:?})",
            matched.process_start_time_ms
        ))));
    }
    Ok(Some(matched))
}

/// Verifies every target in [`ExecutionScope::Windows`] against live `list_windows()`.
/// Closed or PID-reused windows are skipped; returns an error only if all selected windows disappeared.
pub async fn verify_pinned_windows(
    backend: &DesktopBackend,
    targets: &[PinnedWindowTarget],
) -> GlideResult<Vec<WindowInfo>> {
    let windows = backend.list_windows().await.map_err(|e| {
        GlideError::Backend(axp_cu::CuError::Backend(format!(
            "failed to list windows while verifying pins: {e}"
        )))
    })?;
    let mut alive = Vec::new();
    for target in targets {
        if let Some(matched) = windows.iter().find(|w| {
            w.window_id
                .as_deref()
                .is_some_and(|id| axp_cu::window_id_matches(id, &target.window_id))
                && w.pid == Some(target.pid)
                && target
                    .process_start_time_ms
                    .is_none_or(|exp| w.process_start_time_ms == Some(exp))
        }) {
            alive.push(matched.clone());
        }
    }
    if alive.is_empty() {
        return Err(GlideError::Backend(axp_cu::CuError::Backend(
            "all pinned windows are no longer present".to_string(),
        )));
    }
    Ok(alive)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BackgroundActionTranslation {
    Execute(Action),
    Blocked { action: String, reason: String },
}

pub(crate) fn summarize_a11y_delta_for_turn(
    prev: &mut Option<(String, u64, axp_cu::CompactA11ySnapshot)>,
    surface_key: &str,
    turn_seq: u64,
    curr: Option<&axp_cu::CompactA11ySnapshot>,
) -> Option<String> {
    let Some(curr_snap) = curr else {
        *prev = None;
        return None;
    };
    let summary = match prev.as_ref() {
        Some((prev_key, prev_seq, prev_snap)) if prev_key == surface_key => {
            let prev_seq = *prev_seq;
            let delta =
                axp_cu::compute_a11y_delta(Some(prev_snap), curr_snap, turn_seq, Some(prev_seq));
            if delta.unchanged {
                Some(format!("A11y delta since turn {prev_seq}: unchanged"))
            } else if !delta.full_reset {
                Some(format!(
                    "A11y delta since turn {prev_seq}: +{} added, ~{} changed, -{} removed",
                    delta.added.len(),
                    delta.changed.len(),
                    delta.removed.len()
                ))
            } else {
                None
            }
        }
        _ => None,
    };
    *prev = Some((surface_key.to_string(), turn_seq, curr_snap.clone()));
    summary
}

fn scene_surface_key(
    composite_layout: Option<&crate::perception::CompositeMonitorLayout>,
    multi_surface_layout: Option<&crate::perception::MultiSurfaceLayout>,
    resolved_monitor_id: Option<&str>,
) -> String {
    if let Some(layout) = composite_layout {
        let mut ids: Vec<&str> = layout
            .placements
            .iter()
            .map(|p| p.monitor.id.as_str())
            .collect();
        ids.sort_unstable();
        format!("composite:{}", ids.join(","))
    } else if let Some(layout) = multi_surface_layout {
        let keys: Vec<&str> = layout.entries.iter().map(|e| e.os_id.as_str()).collect();
        format!("multi:{}", keys.join(","))
    } else {
        format!("monitor:{}", resolved_monitor_id.unwrap_or("primary"))
    }
}

fn a11y_surface_key(
    turn_scope: &ExecutionScope,
    active_win: Option<&WindowInfo>,
    cached_a11y_window_id: Option<&str>,
) -> Option<String> {
    if matches!(turn_scope, ExecutionScope::Windows { .. }) {
        if let Some(id) = cached_a11y_window_id.filter(|s| !s.is_empty()) {
            return Some(format!("win:{id}"));
        }
        if let Some(id) = active_win
            .and_then(|w| w.window_id.as_deref())
            .filter(|s| !s.is_empty())
        {
            return Some(format!("win:{id}"));
        }
    } else if let Some(id) = active_win
        .and_then(|w| w.window_id.as_deref())
        .filter(|s| !s.is_empty())
        .or_else(|| cached_a11y_window_id.filter(|s| !s.is_empty()))
    {
        return Some(format!("win:{id}"));
    }

    let win = active_win?;
    let app = win.app_name.as_deref().map(str::trim).unwrap_or("");
    let title = win.title.trim();
    if app.is_empty() && title.is_empty() {
        None
    } else {
        Some(format!("win-meta:{app}|{title}"))
    }
}

fn is_editable_a11y_role(role: &str) -> bool {
    let r = role.to_ascii_lowercase();
    matches!(
        r.as_str(),
        "textfield"
            | "text field"
            | "entry"
            | "textbox"
            | "text box"
            | "edit"
            | "searchbox"
            | "search box"
            | "textarea"
            | "text area"
            | "combobox"
            | "combo box"
            | "passwordtext"
    )
}

pub(crate) fn translate_action_for_background_window(
    action: Action,
    mode: ExecutionMode,
    allow_focus_fallback: bool,
    display: Option<&axp_cu::DisplayGeometry>,
    candidates: &[axp_cu::reactive::ActionCandidate],
    last_targeted_editable_node_id: &mut Option<String>,
) -> BackgroundActionTranslation {
    let tx = CoordTransform::new(
        display.copied(),
        (
            display.map_or(0, |d| d.physical_width),
            display.map_or(0, |d| d.physical_height),
        ),
    );
    let translate_pt =
        |px_x: i32, px_y: i32| -> (i32, i32) { tx.window_frame_to_desktop_input(px_x, px_y) };

    // Unconditionally translate spatial coordinates from window-frame to desktop-global space.
    let translated = match action {
        Action::Click {
            x,
            y,
            button,
            double,
            surface,
        } => {
            let (gx, gy) = translate_pt(x, y);
            Action::Click {
                x: gx,
                y: gy,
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
            let (gfx, gfy) = translate_pt(from_x, from_y);
            let (gtx, gty) = translate_pt(to_x, to_y);
            Action::Drag {
                from_x: gfx,
                from_y: gfy,
                to_x: gtx,
                to_y: gty,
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
            let (gx, gy) = translate_pt(x, y);
            Action::Scroll {
                x: gx,
                y: gy,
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
            let (gx, gy) = translate_pt(x, y);
            let (gto_x, gto_y) = match (to_x, to_y) {
                (Some(tx_x), Some(tx_y)) => {
                    let (a, b) = translate_pt(tx_x, tx_y);
                    (Some(a), Some(b))
                }
                other => other,
            };
            Action::Annotate {
                id,
                shape,
                x: gx,
                y: gy,
                width,
                height,
                to_x: gto_x,
                to_y: gto_y,
                label,
                step_number,
                ttl_ms,
                surface,
                to_surface,
            }
        }
        other => other,
    };

    if mode == ExecutionMode::DryRun {
        return BackgroundActionTranslation::Execute(translated);
    }
    if mode == ExecutionMode::Guide {
        return match translated {
            Action::Click { x, y, surface, .. } => {
                BackgroundActionTranslation::Execute(Action::Annotate {
                    id: None,
                    shape: crate::action::AnnotationShape::Highlight,
                    x,
                    y,
                    width: Some(24),
                    height: Some(24),
                    to_x: None,
                    to_y: None,
                    label: None,
                    step_number: None,
                    ttl_ms: None,
                    surface,
                    to_surface: None,
                })
            }
            other => BackgroundActionTranslation::Execute(other),
        };
    }

    match translated {
        Action::A11yInvoke { node_id } => {
            BackgroundActionTranslation::Execute(Action::A11yInvoke { node_id })
        }
        Action::A11ySetValue { node_id, text } => {
            BackgroundActionTranslation::Execute(Action::A11ySetValue { node_id, text })
        }
        Action::Done { summary } => BackgroundActionTranslation::Execute(Action::Done { summary }),
        Action::AskUser { question } => {
            BackgroundActionTranslation::Execute(Action::AskUser { question })
        }
        Action::Capture => BackgroundActionTranslation::Execute(Action::Capture),
        Action::Label { text } => BackgroundActionTranslation::Execute(Action::Label { text }),
        Action::ClearAnnotations => BackgroundActionTranslation::Execute(Action::ClearAnnotations),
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
        } => BackgroundActionTranslation::Execute(Action::Annotate {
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
        }),
        Action::Click {
            x,
            y,
            button,
            double,
            surface,
        } => {
            let is_left_single = button.eq_ignore_ascii_case("left") && !double;
            let (hx, hy) = match display {
                Some(d) if d.input_space == axp_cu::InputCoordSpace::LogicalPoints => {
                    let scale = if d.scale_factor > 0.0 {
                        d.scale_factor
                    } else {
                        1.0
                    };
                    (
                        (x as f32 * scale).round() as i32,
                        (y as f32 * scale).round() as i32,
                    )
                }
                _ => (x, y),
            };
            if is_left_single
                && let Some(hit) = candidates.iter().find(|c| {
                    if c.source != axp_cu::reactive::CandidateSource::A11y {
                        return false;
                    }
                    let Some(b) = c.bbox else {
                        return false;
                    };
                    hx >= b.x as i32
                        && hx <= (b.x + b.width) as i32
                        && hy >= b.y as i32
                        && hy <= (b.y + b.height) as i32
                })
            {
                let node_id = hit
                    .id
                    .strip_prefix("a11y:")
                    .unwrap_or(hit.id.as_str())
                    .to_string();
                if is_editable_a11y_role(hit.role.as_deref().unwrap_or("")) {
                    *last_targeted_editable_node_id = Some(node_id.clone());
                } else {
                    *last_targeted_editable_node_id = None;
                }
                return BackgroundActionTranslation::Execute(Action::A11yInvoke { node_id });
            }
            if allow_focus_fallback {
                BackgroundActionTranslation::Execute(Action::Click {
                    x,
                    y,
                    button,
                    double,
                    surface,
                })
            } else {
                let reason = if !is_left_single {
                    format!("background {button} double={double} click requires focus fallback")
                } else {
                    format!("no pinned a11y candidate at ({x}, {y}) and focus fallback is disabled")
                };
                BackgroundActionTranslation::Blocked {
                    action: "click".to_string(),
                    reason,
                }
            }
        }
        Action::TypeText { text, press_enter } => {
            if !press_enter && let Some(node_id) = last_targeted_editable_node_id.clone() {
                return BackgroundActionTranslation::Execute(Action::A11ySetValue {
                    node_id,
                    text,
                });
            }
            if allow_focus_fallback {
                BackgroundActionTranslation::Execute(Action::TypeText { text, press_enter })
            } else {
                let reason = if press_enter {
                    "type_text with press_enter requires focus fallback".to_string()
                } else {
                    "no previously targeted editable a11y node and focus fallback is disabled"
                        .to_string()
                };
                BackgroundActionTranslation::Blocked {
                    action: "type_text".to_string(),
                    reason,
                }
            }
        }
        Action::Hotkey { keys } => {
            if allow_focus_fallback {
                BackgroundActionTranslation::Execute(Action::Hotkey { keys })
            } else {
                BackgroundActionTranslation::Blocked {
                    action: "hotkey".to_string(),
                    reason: "hotkey requires focus fallback".to_string(),
                }
            }
        }
        Action::Scroll {
            x,
            y,
            clicks,
            surface,
        } => {
            if allow_focus_fallback {
                BackgroundActionTranslation::Execute(Action::Scroll {
                    x,
                    y,
                    clicks,
                    surface,
                })
            } else {
                BackgroundActionTranslation::Blocked {
                    action: "scroll".to_string(),
                    reason: "scroll requires focus fallback".to_string(),
                }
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
            if allow_focus_fallback {
                BackgroundActionTranslation::Execute(Action::Drag {
                    from_x,
                    from_y,
                    to_x,
                    to_y,
                    button,
                    duration_ms,
                    from_surface,
                    to_surface,
                })
            } else {
                BackgroundActionTranslation::Blocked {
                    action: "drag".to_string(),
                    reason: "drag requires focus fallback".to_string(),
                }
            }
        }
        Action::OpenTarget { target } => {
            if allow_focus_fallback {
                BackgroundActionTranslation::Execute(Action::OpenTarget { target })
            } else {
                BackgroundActionTranslation::Blocked {
                    action: "open_target".to_string(),
                    reason: "open_target requires focus fallback".to_string(),
                }
            }
        }
    }
}

/// Runtime parameters controlling the multi-turn observation loop.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunConfig {
    /// Maximum observe -> plan -> act iterations before stopping.
    pub max_turns: usize,
    /// Capture JPEG screenshots via `axp-cu` before planning.
    pub observe_screen: bool,
    /// Capture compact accessibility snapshots via `axp-cu` before planning.
    pub observe_a11y: bool,
    /// Upper bound on interactive accessibility nodes included per turn.
    pub max_a11y_nodes: usize,
    /// Optional spoken TTS replies (off by default).
    pub speak_replies: bool,
    /// When true and compact a11y nodes are available, skip uploading the screenshot
    /// on turn 1 to cut latency and token cost (falls back to vision automatically if a11y is empty).
    pub a11y_first: bool,
    /// Optional fast local System-1 provider id (e.g. `"blazr"` or `"ollama"`)
    /// used for quick questions and ambiguous prompt triage before System 2.
    pub system1_provider: Option<String>,
    /// Record compact [`TrajectoryRecord`] entries to local JSONL for offline System-1 training.
    pub record_trajectories: bool,
    /// Optional monitor identifier for multi-monitor capture (`capture_monitor` / `capture_monitor_raw`).
    pub monitor_id: Option<String>,
    /// Optional fallback provider to escalate to when recovery reaches `L2Pivot` or higher.
    #[serde(default)]
    pub fallback_provider: Option<ProviderSpec>,
    /// Optional thinking-level override applied on normal turns (`< L2Pivot`).
    #[serde(default)]
    pub model_thinking_override: Option<crate::provider::ThinkingLevel>,
    /// Optional thinking-level override applied when recovery reaches `L2Pivot` or higher.
    #[serde(default)]
    pub l2_thinking_override: Option<crate::provider::ThinkingLevel>,
    /// When true, attempt local System-1 policies on A11y+CDP candidates before
    /// heavy JPEG/Base64/OCR encoding.
    #[serde(default = "default_true")]
    pub progressive_perception: bool,
    /// Rust-owned trust policy for web URL safety evaluation.
    #[serde(default)]
    pub trust_policy: crate::safety::TrustPolicy,
    /// Origin of the user prompt (`Typed`, `Voice`, or `Api`).
    #[serde(default)]
    pub input_source: crate::session::InputSource,
    /// Optional timeout in milliseconds for `AskUser` prompts (`None` disables timeout).
    #[serde(default = "default_ask_user_timeout_ms")]
    pub ask_user_timeout_ms: Option<u64>,
    /// System-1 tiered action policy settings.
    #[serde(default)]
    pub system1: System1Config,
    /// Action execution pacing preset.
    #[serde(default)]
    pub action_speed: ActionSpeed,
    /// Optional CDP bridge settings.
    #[serde(default)]
    pub cdp: CdpConfig,
    /// Privacy and secure-field masking settings.
    #[serde(default)]
    pub privacy: crate::config::PrivacyConfig,
    /// Execution scope (`FullDesktop`, `AllMonitors`, `Monitor`, `Monitors`, `BackgroundWindow`, or `Windows`).
    #[serde(default)]
    pub scope: ExecutionScope,
    /// Multi-display capture strategy when multiple displays are selected.
    #[serde(default)]
    pub all_displays_mode: crate::config::AllDisplaysMode,
    /// Ranked BCP-47 preferred languages copied from `RuntimeConfig.voice`.
    #[serde(default)]
    pub preferred_languages: Vec<String>,
    /// Assistant reply language policy copied from `RuntimeConfig.voice`.
    #[serde(default)]
    pub response_language_policy: crate::config::ResponseLanguagePolicy,
    /// High-level local vs. hybrid vs. cloud routing profile copied from `RuntimeConfig.execution`.
    #[serde(default)]
    pub routing_profile: crate::config::RoutingProfile,
}

impl RunConfig {
    /// Builds a [`RunConfig`] from [`crate::config::RuntimeConfig`] so CLI, Tauri,
    /// and server surfaces share identical config mapping without drifting.
    #[must_use]
    pub fn from_runtime(
        runtime_cfg: &crate::config::RuntimeConfig,
        scope: ExecutionScope,
        monitor_id: Option<String>,
        trust_policy: crate::safety::TrustPolicy,
        input_source: crate::session::InputSource,
    ) -> Self {
        let fallback_provider = runtime_cfg
            .execution
            .fallback_provider
            .as_deref()
            .and_then(|raw| ProviderSpec::parse(raw).ok());
        let progressive_perception = runtime_cfg.execution.progressive_perception
            && !matches!(
                runtime_cfg.execution.routing_profile,
                crate::config::RoutingProfile::Cloud
            );
        Self {
            max_turns: runtime_cfg.execution.max_turns,
            monitor_id,
            scope,
            system1: runtime_cfg.system1.clone(),
            system1_provider: runtime_cfg.execution.system1_provider.clone(),
            fallback_provider,
            progressive_perception,
            trust_policy,
            input_source,
            action_speed: runtime_cfg.execution.speed,
            cdp: runtime_cfg.cdp.clone(),
            privacy: runtime_cfg.privacy.clone(),
            all_displays_mode: runtime_cfg.execution.all_displays_mode,
            preferred_languages: runtime_cfg.voice.preferred_languages.clone(),
            response_language_policy: runtime_cfg.voice.response_language_policy,
            routing_profile: runtime_cfg.execution.routing_profile,
            ..Self::default()
        }
    }
}

struct FallbackFrame {
    bytes: Vec<u8>,
    mime_type: String,
    width: Option<u32>,
    height: Option<u32>,
}

fn default_true() -> bool {
    true
}

fn default_ask_user_timeout_ms() -> Option<u64> {
    Some(45_000)
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            max_turns: crate::config::DEFAULT_MAX_TURNS,
            observe_screen: true,
            observe_a11y: true,
            max_a11y_nodes: 80,
            speak_replies: false,
            a11y_first: false,
            system1_provider: None,
            record_trajectories: false,
            monitor_id: None,
            fallback_provider: None,
            model_thinking_override: None,
            l2_thinking_override: None,
            progressive_perception: true,
            trust_policy: crate::safety::TrustPolicy::default(),
            input_source: crate::session::InputSource::Typed,
            ask_user_timeout_ms: default_ask_user_timeout_ms(),
            system1: System1Config::default(),
            action_speed: ActionSpeed::default(),
            cdp: CdpConfig::default(),
            privacy: crate::config::PrivacyConfig::default(),
            scope: ExecutionScope::FullDesktop,
            all_displays_mode: crate::config::AllDisplaysMode::default(),
            preferred_languages: Vec::new(),
            response_language_policy: crate::config::ResponseLanguagePolicy::default(),
            routing_profile: crate::config::RoutingProfile::default(),
        }
    }
}

/// Outcome of a single planned step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepReport {
    pub turn: usize,
    pub action: Action,
    pub description: String,
    pub safety: SafetyDecision,
    pub executed: bool,
    pub output: String,
}

/// Streaming event emitted during a run (shared by CLI and Tauri UI).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RunEvent {
    TurnStarted {
        turn: usize,
        has_screen: bool,
        a11y_nodes: usize,
    },
    Planned {
        turn: usize,
        source: String,
        count: usize,
    },
    StepCompleted(StepReport),
    AwaitingUser(AskUserRequest),
    Interrupted {
        reason: String,
    },
    Finished {
        turns: usize,
        summary: Option<String>,
    },
}

#[derive(Debug)]
struct StepExec {
    step: StepReport,
    changed: Option<bool>,
    changed_ratio: Option<f32>,
    post_frame: Option<RawFrame>,
    target_editable: Option<bool>,
    target: Option<crate::safety::TargetInfo>,
    failed: bool,
}

pub(crate) struct ScopeCapture<'a> {
    pub(crate) inner: &'a DesktopBackend,
    pub(crate) monitor_id: Option<&'a str>,
    pub(crate) window_id: Option<&'a str>,
}

impl axp_cu::ScreenCapture for ScopeCapture<'_> {
    fn capture_screen(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::Screenshot>> {
        if let Some(wid) = self.window_id {
            return self.inner.capture_window(wid);
        }
        match self.monitor_id {
            Some(id) => Box::pin(self.inner.capture_monitor(id)),
            None => self.inner.capture_screen(),
        }
    }

    fn capture_raw(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<RawFrame>>> {
        if let Some(wid) = self.window_id {
            return self.inner.capture_window_raw(wid);
        }
        match self.monitor_id {
            Some(id) => Box::pin(async move { self.inner.capture_monitor_raw(id).await }),
            None => self.inner.capture_raw(),
        }
    }
}

struct StepSafetyInput<'a> {
    step: usize,
    skip_settle: bool,
    prompt_context: &'a str,
    raw_a11y: Option<&'a A11ySnapshot>,
    compact_a11y: Option<&'a CompactA11ySnapshot>,
    active_window: Option<&'a WindowInfo>,
    modal_detected: bool,
    recent_copy_window: &'a mut Option<String>,
    recent_typed_in_shell: Option<&'a str>,
    user_clarifications: &'a [(String, String)],
    monitor: Option<&'a UserTakeoverMonitor>,
    reused_pre_frame: Option<RawFrame>,
    ocr_candidates: &'a [axp_cu::reactive::ActionCandidate],
    display: Option<&'a axp_cu::DisplayGeometry>,
    monitor_id: Option<&'a str>,
}

/// Final result of running a user prompt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunOutcome {
    pub prompt: String,
    pub source: String,
    pub mode: ExecutionMode,
    pub backend: String,
    pub turns: usize,
    pub done_summary: Option<String>,
    pub steps: Vec<StepReport>,
}

/// Orchestrates Gliderun prompt execution against a [`DesktopBackend`] using
/// pluggable [`PlannerRegistry`] and [`VoiceRegistry`] harnesses.
enum OcrSlot {
    Uninitialized,
    Ready(Option<Arc<dyn OcrEngine>>),
}

/// Race-free cancellation signal pairing an atomic flag with a `tokio::sync::Notify`.
#[derive(Debug, Clone, Default)]
pub struct CancelSignal {
    flag: Arc<AtomicBool>,
    notify: Arc<tokio::sync::Notify>,
}

impl CancelSignal {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_flag(flag: Arc<AtomicBool>) -> Self {
        Self {
            flag,
            notify: Arc::new(tokio::sync::Notify::new()),
        }
    }

    pub fn flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.flag)
    }

    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    pub async fn cancelled(&self) {
        let notified = self.notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if self.is_cancelled() {
            return;
        }
        notified.await;
    }
}

pub struct GlideRunner {
    backend: Arc<DesktopBackend>,
    provider: ProviderSpec,
    mode: ExecutionMode,
    config: RunConfig,
    planners: Arc<PlannerRegistry>,
    voice: Arc<VoiceRegistry>,
    cancel_signal: CancelSignal,
    tiered: Option<TieredController>,
    custom_tiered: bool,
    system1_ctx: Arc<std::sync::RwLock<System1TurnContext>>,
    screen_hub: Option<Arc<WarmScreenHub>>,
    capture_guard: Option<Arc<dyn CaptureVisibilityGuard>>,
    ocr: OcrSlot,
    ocr_cache: std::sync::Mutex<crate::perception::OcrResultCache>,
    trajectory_logger: Option<TrajectoryLogger>,
    confirm_handler: Option<Arc<dyn ConfirmHandler>>,
    ask_user_handler: Option<Arc<dyn AskUserHandler>>,
    session: Option<crate::session::SharedSession>,
    preferred_target_window: Option<String>,
    trace_bus: Option<TraceBus>,
    initial_run_state: Option<RunState>,
    semantic_judge: Option<Arc<dyn SemanticSafetyJudge>>,
    run_id_override: Option<u64>,
    scope_override: Option<Arc<std::sync::RwLock<ExecutionScope>>>,
    desktop_lease: DesktopControlLease,
}

impl GlideRunner {
    /// Creates a runner using built-in planners plus `~/.config/gliderun/providers.toml` if present.
    pub fn new(backend: DesktopBackend, provider: ProviderSpec, mode: ExecutionMode) -> Self {
        let planners =
            PlannerRegistry::load_default().unwrap_or_else(|_| PlannerRegistry::with_defaults());
        Self::with_registries(
            backend,
            provider,
            mode,
            Arc::new(planners),
            Arc::new(VoiceRegistry::with_defaults()),
        )
    }

    /// Creates a runner with a shared `Arc<DesktopBackend>` and caller-supplied registries.
    pub fn from_shared_backend(
        backend: Arc<DesktopBackend>,
        planners: Arc<PlannerRegistry>,
        voice: Arc<VoiceRegistry>,
        provider: ProviderSpec,
        mode: ExecutionMode,
    ) -> Self {
        let config = RunConfig::default();
        let trajectory_logger = if config.record_trajectories {
            TrajectoryLogger::default_location()
        } else {
            None
        };
        let system1_ctx = Arc::new(std::sync::RwLock::new(System1TurnContext::default()));
        let min_action_prob = if config.system1.act_threshold.is_finite() {
            config.system1.act_threshold.clamp(0.0, 1.0)
        } else {
            0.82
        };
        let default_policy = Arc::new(CompositeSystem1Policy::new(
            Arc::clone(&system1_ctx),
            &config.system1,
        ));
        Self {
            backend,
            provider,
            mode,
            config,
            planners,
            voice,
            cancel_signal: CancelSignal::new(),
            tiered: Some(
                TieredController::new(TieredConfig {
                    min_action_prob,
                    ..TieredConfig::default()
                })
                .with_tier0(default_policy),
            ),
            custom_tiered: false,
            system1_ctx,
            screen_hub: None,
            capture_guard: None,
            ocr: OcrSlot::Uninitialized,
            ocr_cache: std::sync::Mutex::new(
                crate::perception::OcrResultCache::with_default_capacity(),
            ),
            trajectory_logger,
            confirm_handler: None,
            ask_user_handler: None,
            semantic_judge: None,
            session: None,
            preferred_target_window: None,
            trace_bus: None,
            initial_run_state: None,
            run_id_override: None,
            scope_override: None,
            desktop_lease: DesktopControlLease::new(),
        }
    }

    /// Attaches a shared [`DesktopControlLease`] so step execution acquires and
    /// releases physical OS ownership without holding it across LLM planning waits.
    #[must_use]
    pub fn with_desktop_lease(mut self, lease: DesktopControlLease) -> Self {
        self.desktop_lease = lease;
        self
    }

    /// Returns `(exact_hits, partial_hits, misses)` for this runner's [`OcrResultCache`].
    #[must_use]
    pub fn ocr_cache_stats(&self) -> (u64, u64, u64) {
        self.ocr_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats()
    }

    /// Returns an [`ActionExecutor`] backed by this runner's backend and lease.
    #[must_use]
    pub fn action_executor(&self) -> ActionExecutor {
        ActionExecutor::new(Arc::clone(&self.backend), self.desktop_lease.clone())
    }

    fn ensure_provider_allowed(
        &self,
        spec: &ProviderSpec,
        providers_cfg: Option<&crate::config::ProvidersConfig>,
    ) -> GlideResult<()> {
        if self.config.routing_profile == crate::config::RoutingProfile::Local
            && crate::secure_mask::is_remote_provider(spec, providers_cfg)
        {
            return Err(GlideError::Blocked(format!(
                "RoutingProfile::Local forbids remote provider `{}`",
                spec.provider
            )));
        }
        Ok(())
    }

    /// Overrides the generated `run_id` for trace correlation.
    #[must_use]
    pub fn with_run_id(mut self, run_id: u64) -> Self {
        self.run_id_override = Some(run_id);
        self
    }

    /// Seeds an initial [`RunState`] for mid-session or resumed runs.
    #[must_use]
    pub fn with_initial_run_state(mut self, state: RunState) -> Self {
        self.initial_run_state = Some(state);
        self
    }

    /// Creates a runner with caller-supplied planner and voice registries.
    pub fn with_registries(
        backend: DesktopBackend,
        provider: ProviderSpec,
        mode: ExecutionMode,
        planners: Arc<PlannerRegistry>,
        voice: Arc<VoiceRegistry>,
    ) -> Self {
        Self::from_shared_backend(Arc::new(backend), planners, voice, provider, mode)
    }

    /// Attaches an interactive [`ConfirmHandler`] for `ExecutionMode::Confirm`.
    pub fn with_confirm_handler(mut self, handler: Arc<dyn ConfirmHandler>) -> Self {
        self.confirm_handler = Some(handler);
        self
    }

    /// Attaches an interactive [`AskUserHandler`] for `Action::AskUser` and L3 escalations.
    pub fn with_ask_user_handler(mut self, handler: Arc<dyn AskUserHandler>) -> Self {
        self.ask_user_handler = Some(handler);
        self
    }

    /// Attaches a shared [`crate::session::ConversationSession`] for multi-turn memory.
    #[must_use]
    pub fn with_session(mut self, session: crate::session::SharedSession) -> Self {
        self.session = Some(session);
        self
    }

    /// Sets a preferred target window title or ID to focus before falling back to window enumeration.
    #[must_use]
    pub fn with_target_window(mut self, target: Option<String>) -> Self {
        self.preferred_target_window = target;
        self
    }

    /// Overrides the [`TrustPolicy`] used by the safety gate for this runner.
    #[must_use]
    pub fn with_trust_policy(mut self, policy: crate::safety::TrustPolicy) -> Self {
        self.config.trust_policy = policy;
        self
    }

    /// Attaches a passive [`TraceBus`] for real-time trace event observation.
    #[must_use]
    pub fn with_trace_bus(mut self, bus: TraceBus) -> Self {
        self.trace_bus = Some(bus);
        self
    }

    /// Attaches an optional semantic safety judge for ambiguous deterministically-`Safe` actions.
    pub fn with_semantic_judge(mut self, judge: Arc<dyn SemanticSafetyJudge>) -> Self {
        self.semantic_judge = Some(judge);
        self
    }

    fn emit_trace(&self, event: TraceEvent) {
        if let Some(bus) = &self.trace_bus {
            bus.emit(event);
        }
    }

    /// Attaches a custom local [`OcrEngine`] (e.g. [`QppOcrEngine`] or a test mock)
    /// for visual text extraction when accessibility trees are sparse.
    #[must_use]
    pub fn with_ocr_engine(mut self, engine: Arc<dyn OcrEngine>) -> Self {
        self.ocr = OcrSlot::Ready(Some(engine));
        self
    }

    /// Attaches a pre-resolved/cached [`OcrEngine`] (including `None` if unavailable),
    /// bypassing lazy default ONNX initialization.
    #[must_use]
    pub fn with_cached_ocr(mut self, engine: Option<Arc<dyn OcrEngine>>) -> Self {
        self.ocr = OcrSlot::Ready(engine);
        self
    }

    /// Overrides the multi-turn [`RunConfig`].
    #[must_use]
    pub fn with_config(mut self, config: RunConfig) -> Self {
        if config.record_trajectories && self.trajectory_logger.is_none() {
            self.trajectory_logger = TrajectoryLogger::default_location();
        }
        if !config.system1.enabled {
            self.tiered = None;
            self.custom_tiered = false;
        } else if !self.custom_tiered {
            let t = config.system1.act_threshold;
            let min_action_prob = if t.is_finite() {
                t.clamp(0.0, 1.0)
            } else {
                0.82
            };
            self.tiered = Some(
                TieredController::new(TieredConfig {
                    min_action_prob,
                    ..TieredConfig::default()
                })
                .with_tier0(Arc::new(CompositeSystem1Policy::new(
                    Arc::clone(&self.system1_ctx),
                    &config.system1,
                ))),
            );
        }
        let (scope, monitor_id) = normalize_scope_and_monitor(config.scope, config.monitor_id);
        self.config = RunConfig {
            scope,
            monitor_id,
            ..config
        };
        self
    }

    /// Overrides the [`ExecutionScope`] (`FullDesktop`, `AllMonitors`, `Monitor`, or pinned `BackgroundWindow`).
    #[must_use]
    pub fn with_scope(mut self, scope: ExecutionScope) -> Self {
        let (norm_scope, norm_monitor) =
            normalize_scope_and_monitor(scope, self.config.monitor_id.take());
        self.config.scope = norm_scope;
        self.config.monitor_id = norm_monitor;
        self
    }

    /// Attaches a live [`ExecutionScope`] handle snapshotted once at the start of each turn.
    #[must_use]
    pub fn with_scope_override(mut self, scope: Arc<std::sync::RwLock<ExecutionScope>>) -> Self {
        self.scope_override = Some(scope);
        self
    }

    fn resolve_current_scope(&self) -> ExecutionScope {
        if let Some(handle) = &self.scope_override {
            handle.read().unwrap_or_else(|e| e.into_inner()).clone()
        } else {
            self.config.scope.clone()
        }
    }

    fn is_background_window_for(scope: &ExecutionScope) -> bool {
        matches!(
            scope,
            ExecutionScope::BackgroundWindow { .. } | ExecutionScope::Windows { .. }
        )
    }

    fn background_scope_for(scope: &ExecutionScope) -> Option<(&str, u32, Option<u64>, bool)> {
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
            ExecutionScope::FullDesktop
            | ExecutionScope::AllMonitors
            | ExecutionScope::Monitor { .. }
            | ExecutionScope::Monitors { .. } => None,
        }
    }

    /// Returns `true` when this runner is pinned to a background window scope (single or multi).
    pub fn is_background_window(&self) -> bool {
        Self::is_background_window_for(&self.config.scope)
    }

    /// Returns `(window_id, pid, process_start_time_ms, allow_focus_fallback)` when pinned
    /// to a single or multi-window scope (for `Windows`, returns the first pinned target).
    pub fn background_scope(&self) -> Option<(&str, u32, Option<u64>, bool)> {
        Self::background_scope_for(&self.config.scope)
    }

    /// Attaches a shared [`WarmScreenHub`] to reuse fresh captured frames during `observe`.
    #[must_use]
    pub fn with_screen_hub(mut self, hub: Arc<WarmScreenHub>) -> Self {
        self.screen_hub = Some(hub);
        self
    }

    /// Attaches a [`CaptureVisibilityGuard`] invoked around direct observation captures.
    #[must_use]
    pub fn with_capture_guard(mut self, guard: Arc<dyn CaptureVisibilityGuard>) -> Self {
        self.capture_guard = Some(guard);
        self
    }

    /// Attaches a model-agnostic `axp-cu-reactive` System-1 [`ActionPolicy`]
    /// (e.g. a local JEPA / typed-decision model or [`axp_cu::reactive::LabelMatchPolicy`]).
    #[must_use]
    pub fn with_system1_policy(mut self, policy: Arc<dyn ActionPolicy>) -> Self {
        let min_action_prob = if self.config.system1.act_threshold.is_finite() {
            self.config.system1.act_threshold.clamp(0.0, 1.0)
        } else {
            0.82
        };
        self.tiered = Some(
            TieredController::new(TieredConfig {
                min_action_prob,
                ..TieredConfig::default()
            })
            .with_tier0(Arc::new(CompositeSystem1Policy::new(
                Arc::clone(&self.system1_ctx),
                &self.config.system1,
            )))
            .with_tier1(policy),
        );
        self.custom_tiered = true;
        self
    }

    /// Attaches a custom [`TieredController`] (Tier-0 + Tier-1 policies and thresholds).
    #[must_use]
    pub fn with_tiered_controller(mut self, controller: TieredController) -> Self {
        self.tiered = Some(controller);
        self.custom_tiered = true;
        self
    }

    /// Attaches a local JSONL [`TrajectoryLogger`] for offline System-1 dataset collection.
    #[must_use]
    pub fn with_trajectory_logger(mut self, logger: TrajectoryLogger) -> Self {
        self.trajectory_logger = Some(logger);
        self
    }

    /// Attaches an external cancellation flag (e.g. wired to `Esc` or Stop button).
    #[must_use]
    pub fn with_cancel_flag(mut self, cancel: Arc<AtomicBool>) -> Self {
        self.cancel_signal = CancelSignal::from_flag(cancel);
        self
    }

    /// Attaches an external [`CancelSignal`] for instant async cancellation.
    #[must_use]
    pub fn with_cancel_signal(mut self, signal: CancelSignal) -> Self {
        self.cancel_signal = signal;
        self
    }

    /// Returns a clone of the runner's cancellation handle.
    pub fn cancel_handle(&self) -> Arc<AtomicBool> {
        self.cancel_signal.flag()
    }

    /// Returns a clone of the runner's [`CancelSignal`].
    pub fn cancel_signal(&self) -> CancelSignal {
        self.cancel_signal.clone()
    }

    /// Transcribes an audio file with the chosen voice engine and executes the resulting prompt.
    pub async fn run_audio(
        &self,
        voice_engine_id: Option<&str>,
        req: &TranscribeRequest,
    ) -> GlideResult<RunOutcome> {
        let engine = match voice_engine_id {
            Some(id) => self.voice.get(id)?,
            None => self.voice.default_engine()?,
        };
        let transcript = tokio::select! {
            biased;
            _ = self.cancel_signal.cancelled() => {
                let _ = self.backend.release_all_inputs().await;
                return Err(GlideError::Cancelled);
            }
            res = engine.transcribe(req) => res?,
        };
        if transcript.text.trim().is_empty() {
            return Err(GlideError::InvalidInput(format!(
                "voice engine `{}` returned an empty transcript",
                transcript.engine
            )));
        }
        self.run_with_events_and_source(
            &transcript.text,
            crate::session::InputSource::Voice,
            |_| {},
        )
        .await
    }

    /// Runs a single prompt end-to-end without an event callback.
    pub async fn run(&self, prompt: &str) -> GlideResult<RunOutcome> {
        self.run_with_events(prompt, |_| {}).await
    }

    /// Runs a prompt through instant parsing or the multi-turn observe -> plan -> act loop,
    /// streaming [`RunEvent`]s to `on_event`.
    pub async fn run_with_events<F>(&self, prompt: &str, on_event: F) -> GlideResult<RunOutcome>
    where
        F: FnMut(&RunEvent),
    {
        self.run_with_events_and_source(prompt, self.config.input_source, on_event)
            .await
    }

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

            let preconditions = Preconditions {
                expected_frame_seq: if idx == 0 { expected_frame_seq } else { None },
                expected_window_id: initial_window_id.clone(),
                pinned_window_id,
                execution_scope: batch_scope.clone(),
                require_no_modal: !initial_modal_detected,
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
            if let ActionOutcome::PreconditionChanged { reason } = outcome {
                return Err(GlideError::InvalidInput(format!(
                    "precondition changed before action #{turn}: {reason}"
                )));
            }
            reused_pre_frame = exec.post_frame;
            on_event(&RunEvent::StepCompleted(exec.step.clone()));
            steps.push(exec.step);
        }

        Ok(RunOutcome {
            prompt: String::new(),
            source: "axp_act".to_string(),
            mode: self.mode,
            backend: self.backend.label().to_string(),
            turns: steps.len(),
            done_summary: Some(format!("Executed {} action(s)", steps.len())),
            steps,
        })
    }

    /// Runs a prompt with an explicit [`crate::session::InputSource`], streaming [`RunEvent`]s.
    pub async fn run_with_events_and_source<F>(
        &self,
        prompt: &str,
        input_source: crate::session::InputSource,
        mut on_event: F,
    ) -> GlideResult<RunOutcome>
    where
        F: FnMut(&RunEvent),
    {
        let trimmed = prompt.trim();
        let mut partial_steps: Vec<String> = Vec::new();
        let run_id = self.run_id_override.unwrap_or_else(now_timestamp_ms);
        let mut trace_guard = RunTraceGuard::new(run_id, self.trace_bus.clone());
        let turns_started = trace_guard.turns_started();
        let mut terminal_cancel_reason: Option<String> = None;
        let result = self
            .run_with_events_and_source_inner(
                trimmed,
                input_source,
                run_id,
                &turns_started,
                &mut terminal_cancel_reason,
                |ev| {
                    if let RunEvent::StepCompleted(step) = ev {
                        partial_steps.push(step.action.describe());
                    }
                    on_event(ev);
                },
            )
            .await;
        match &result {
            Ok(outcome) if outcome.done_summary.as_deref() == Some("Cancelled by user") => {
                trace_guard.finish(
                    crate::session::TurnOutcome::Cancelled,
                    outcome.turns,
                    Some(
                        terminal_cancel_reason
                            .clone()
                            .unwrap_or_else(|| "user_stop".to_string()),
                    ),
                );
                if !trimmed.is_empty() {
                    self.record_session_turn(
                        trimmed,
                        None,
                        partial_steps,
                        input_source,
                        crate::session::TurnOutcome::Cancelled,
                    )
                    .await;
                }
            }
            Ok(outcome) => {
                trace_guard.finish(
                    crate::session::TurnOutcome::Completed,
                    outcome.turns,
                    Some("completed".to_string()),
                );
            }
            Err(GlideError::Cancelled) => {
                trace_guard.finish(
                    crate::session::TurnOutcome::Cancelled,
                    0,
                    Some(
                        terminal_cancel_reason
                            .clone()
                            .unwrap_or_else(|| "user_stop".to_string()),
                    ),
                );
                if !trimmed.is_empty() {
                    self.record_session_turn(
                        trimmed,
                        None,
                        partial_steps,
                        input_source,
                        crate::session::TurnOutcome::Cancelled,
                    )
                    .await;
                }
            }
            Err(err) => {
                trace_guard.finish(
                    crate::session::TurnOutcome::Failed,
                    0,
                    Some(err.to_string()),
                );
                if !trimmed.is_empty() {
                    self.record_session_turn(
                        trimmed,
                        Some(err.to_string()),
                        partial_steps,
                        input_source,
                        crate::session::TurnOutcome::Failed,
                    )
                    .await;
                }
            }
        }
        result
    }

    async fn await_ask_user<F>(
        &self,
        handler: &dyn AskUserHandler,
        req: &AskUserRequest,
        turn: usize,
        monitor: Option<&UserTakeoverMonitor>,
        terminal_cancel_reason: &mut Option<String>,
        on_event: &mut F,
    ) -> GlideResult<AskUserReply>
    where
        F: FnMut(&RunEvent),
    {
        on_event(&RunEvent::AwaitingUser(req.clone()));
        if let Some(m) = monitor {
            m.set_suspended(true);
        }
        let reply = if let Some(timeout_ms) = self.config.ask_user_timeout_ms {
            let timeout = tokio::time::sleep(std::time::Duration::from_millis(timeout_ms));
            tokio::pin!(timeout);
            tokio::select! {
                res = handler.ask_user(req) => res,
                _ = self.cancel_signal.cancelled() => Err(GlideError::Cancelled),
                _ = &mut timeout => {
                    handler.on_timeout(&req.id);
                    self.emit_trace(TraceEvent::UserDecision {
                        timestamp_ms: now_timestamp_ms(),
                        turn,
                        kind: "ask_user".to_string(),
                        decision: "timeout".to_string(),
                        detail: None,
                    });
                    on_event(&RunEvent::Interrupted {
                        reason: "ask_user_timeout".to_string(),
                    });
                    *terminal_cancel_reason = Some("ask_user_timeout".to_string());
                    Err(GlideError::Cancelled)
                }
            }
        } else {
            tokio::select! {
                res = handler.ask_user(req) => res,
                _ = self.cancel_signal.cancelled() => Err(GlideError::Cancelled),
            }
        };
        if let Some(m) = monitor {
            m.set_suspended(false);
            m.clear_expected_cursor();
        }
        reply
    }

    async fn run_with_events_and_source_inner<F>(
        &self,
        trimmed: &str,
        input_source: crate::session::InputSource,
        run_id: u64,
        turns_started: &AtomicUsize,
        terminal_cancel_reason: &mut Option<String>,
        mut on_event: F,
    ) -> GlideResult<RunOutcome>
    where
        F: FnMut(&RunEvent),
    {
        if trimmed.is_empty() {
            return Err(GlideError::InvalidInput("prompt cannot be empty".into()));
        }

        self.emit_trace(TraceEvent::RunStarted {
            run_id,
            prompt: trimmed.to_string(),
            input_source,
            mode: self.mode,
            provider: self.provider.provider.clone(),
            timestamp_ms: now_timestamp_ms(),
        });

        if self.cancel_signal.is_cancelled() {
            return Err(GlideError::Cancelled);
        }

        let _hub_active_guard = self.screen_hub.as_ref().map(|h| h.acquire_active_guard());

        let initial_scope = self.resolve_current_scope();
        // Tier-0 deterministic intent classification (<1ms, zero LLM).
        let route = classify_intent(trimmed);
        if !Self::is_background_window_for(&initial_scope)
            && route.tier == RouteTier::Rule
            && let Some(instant_action) = route.instant_action
            && !(self.mode == ExecutionMode::Guide && is_mutating_action(&instant_action))
        {
            turns_started.fetch_add(1, Ordering::Relaxed);
            self.emit_trace(TraceEvent::TurnStarted {
                turn: 1,
                structural_hash: None,
                timestamp_ms: now_timestamp_ms(),
            });
            let source = "instant (tier0)".to_string();
            on_event(&RunEvent::Planned {
                turn: 1,
                source: source.clone(),
                count: 1,
            });
            self.emit_trace(TraceEvent::PhaseChanged {
                turn: 1,
                phase: RunPhase::Executing,
                recovery_level: RecoveryLevel::L0Healthy,
                timestamp_ms: now_timestamp_ms(),
            });
            self.emit_trace(TraceEvent::ActionPlanned {
                turn: 1,
                step: 1,
                dsl: format_action_dsl(&instant_action),
                timestamp_ms: now_timestamp_ms(),
            });
            let approve_all = AtomicBool::new(false);
            let mut expected_cursor: Option<(i32, i32)> = None;
            let takeover = AtomicBool::new(false);
            let mut recent_copy_window: Option<String> = None;
            let mut last_targeted_editable_node_id: Option<String> = None;
            let step_started = Instant::now();
            let exec = self
                .run_step(
                    1,
                    instant_action,
                    &approve_all,
                    &mut expected_cursor,
                    &takeover,
                    &mut last_targeted_editable_node_id,
                    &initial_scope,
                    StepSafetyInput {
                        step: 1,
                        skip_settle: true,
                        prompt_context: trimmed,
                        raw_a11y: None,
                        compact_a11y: None,
                        active_window: None,
                        modal_detected: false,
                        recent_copy_window: &mut recent_copy_window,
                        recent_typed_in_shell: None,
                        user_clarifications: &[],
                        monitor: None,
                        reused_pre_frame: None,
                        ocr_candidates: &[],
                        display: None,
                        monitor_id: if self.scope_override.is_none() {
                            self.config.monitor_id.as_deref()
                        } else {
                            None
                        },
                    },
                )
                .await?;
            let step_outcome = if !exec.step.executed {
                StepOutcomeKind::Denied
            } else if exec.changed == Some(false) {
                StepOutcomeKind::NoOp
            } else {
                StepOutcomeKind::Succeeded
            };
            self.emit_trace(TraceEvent::ActionExecuted {
                turn: 1,
                step: 1,
                dsl: format_action_human(&exec.step.action, exec.target.as_ref()),
                outcome: step_outcome,
                patch_changed: exec.changed,
                patch_delta: exec.changed_ratio,
                latency_ms: step_started.elapsed().as_millis() as u64,
                timestamp_ms: now_timestamp_ms(),
            });
            let step = exec.step;
            on_event(&RunEvent::StepCompleted(step.clone()));
            self.record_session_turn(
                trimmed,
                None,
                vec![crate::session::describe_action_redacted(&step.action)],
                input_source,
                crate::session::TurnOutcome::Completed,
            )
            .await;
            self.emit_trace(TraceEvent::PhaseChanged {
                turn: 1,
                phase: RunPhase::Done,
                recovery_level: RecoveryLevel::L0Healthy,
                timestamp_ms: now_timestamp_ms(),
            });
            on_event(&RunEvent::Finished {
                turns: 1,
                summary: None,
            });
            return Ok(RunOutcome {
                prompt: trimmed.to_string(),
                source,
                mode: self.mode,
                backend: self.backend.label().to_string(),
                turns: 1,
                done_summary: None,
                steps: vec![step],
            });
        }

        let ocr_engine: Option<Arc<dyn OcrEngine>> = match &self.ocr {
            OcrSlot::Uninitialized => tokio::task::spawn_blocking(default_ocr_engine_from_env)
                .await
                .ok()
                .flatten(),
            OcrSlot::Ready(engine) => engine.clone(),
        };

        let providers_cfg_once = crate::config::load_providers_config(None).ok().flatten();

        // Tier-1 optional fast local System-1 model (e.g. blazr / ollama) for questions & triage.
        let system1_resolved = if route.tier == RouteTier::System1 {
            if let Some(spec) = self
                .config
                .system1_provider
                .as_deref()
                .and_then(|id| ProviderSpec::parse(id).ok())
            {
                if self
                    .ensure_provider_allowed(&spec, providers_cfg_once.as_ref())
                    .is_ok()
                {
                    self.planners.resolve(&spec).ok()
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let (planner, model, tier_tag) = if let Some((p, m)) = system1_resolved {
            (p, m, "system1")
        } else {
            self.ensure_provider_allowed(&self.provider, providers_cfg_once.as_ref())?;
            let (p, m) = self.planners.resolve(&self.provider)?;
            (p, m, "provider")
        };
        let source = format!("{tier_tag} ({}:{model})", planner.id());
        let max_turns = self.config.max_turns.max(1);

        let mut steps = Vec::new();
        let mut history = Vec::new();
        let mut done_summary = None;
        let mut turns_completed = 0;
        let mut expected_cursor: Option<(i32, i32)> = None;
        let takeover = AtomicBool::new(false);
        let mut last_frame_hash: Option<u64> = None;
        let mut last_acted_surface_id: Option<String> = None;
        let mut cached_a11y_window_id: Option<String> = None;
        let mut prev_a11y_snapshot: Option<(String, u64, CompactA11ySnapshot)> = None;
        let mut last_mutation_at: Option<Instant> = None;
        let approve_all = AtomicBool::new(false);
        let allow_focus_fallback = Self::background_scope_for(&initial_scope)
            .map(|(_, _, _, allow)| allow)
            .unwrap_or(false);
        let mut monitor = if self.backend.is_native_os()
            && !(Self::is_background_window_for(&initial_scope) && !allow_focus_fallback)
        {
            UserTakeoverMonitor::start(Arc::clone(&self.backend), TakeoverConfig::default()).ok()
        } else {
            None
        };
        let mut last_turn_scope: Option<ExecutionScope> = Some(initial_scope);
        let mut repeat_obs_hash: u64 = 1;
        let mut recent_copy_window: Option<String> = None;
        let mut last_targeted_editable_node_id: Option<String> = None;
        let mut run_state = self
            .initial_run_state
            .clone()
            .unwrap_or_else(|| RunState::new(trimmed));
        if run_state.goal.trim().is_empty() {
            run_state.goal = trimmed.to_string();
        }
        let mut supervisor = RecoveryEngine::new();
        let mut last_structural_hash: Option<u64> = None;
        let mut prev_turn_a11y_clean = false;
        let mut prev_window_info: Option<WindowInfo> = None;
        let mut prev_scene_frame: Option<(String, Arc<RawFrame>)> = None;
        let mut step_counter: usize = 0;
        let mut actions_since_ask: Option<usize> = None;
        let mut anti_ping_pong_used = false;
        let mut consecutive_stale_aborts = 0u32;
        let mut guide_replans: usize = 0;
        const MAX_GUIDE_REPLANS: usize = 2;
        let prompt_lower = trimmed.to_ascii_lowercase();

        for turn in 1..=max_turns {
            if self.cancel_signal.is_cancelled() {
                let _ = self.backend.release_all_inputs().await;
                return Err(GlideError::Cancelled);
            }

            let turn_scope = self.resolve_current_scope();
            if last_turn_scope.as_ref() != Some(&turn_scope) {
                last_frame_hash = None;
                last_acted_surface_id = None;
                cached_a11y_window_id = None;
                prev_a11y_snapshot = None;
                prev_scene_frame = None;
                last_targeted_editable_node_id = None;
                last_structural_hash = None;
                prev_turn_a11y_clean = false;
                let allow_focus_fallback = Self::background_scope_for(&turn_scope)
                    .map(|(_, _, _, allow)| allow)
                    .unwrap_or(false);
                let want_monitor = self.backend.is_native_os()
                    && !(Self::is_background_window_for(&turn_scope) && !allow_focus_fallback);
                if want_monitor != monitor.is_some() {
                    monitor = if want_monitor {
                        UserTakeoverMonitor::start(
                            Arc::clone(&self.backend),
                            TakeoverConfig::default(),
                        )
                        .ok()
                    } else {
                        None
                    };
                }
                last_turn_scope = Some(turn_scope.clone());
            }

            let mut turn_executed_count = 0usize;
            let mut turn_all_actions_clean = true;
            run_state.begin_turn(turn);
            run_state.phase = RunPhase::Planning;
            if turn == 1
                && !Self::is_background_window_for(&turn_scope)
                && !matches!(self.mode, ExecutionMode::DryRun | ExecutionMode::Guide)
            {
                let _ = self.ensure_non_gliderun_focus(&prompt_lower).await;
                last_mutation_at = Some(Instant::now());
            }
            let pinned_win = if Self::is_background_window_for(&turn_scope) {
                verify_pinned_window(&self.backend, &turn_scope).await?
            } else {
                None
            };
            let observe_started_at = Instant::now();
            let (
                mut observation,
                a11y_count,
                raw_a11y,
                compact_a11y,
                raw_frame,
                fallback_frame,
                focused_node,
                focused_probe_ok,
                a11y_tree_ok,
                mut active_win,
                resolved_monitor_id,
                observed_watch,
                composite_layout,
                multi_surface_layout,
                single_monitor,
            ) = tokio::select! {
                biased;
                _ = self.cancel_signal.cancelled() => {
                    let _ = self.backend.release_all_inputs().await;
                    return Err(GlideError::Cancelled);
                }
                res = self.observe(
                    turn,
                    &history,
                    last_frame_hash,
                    last_mutation_at,
                    pinned_win,
                    last_acted_surface_id.as_deref(),
                    &turn_scope,
                ) => res,
            };
            if matches!(turn_scope, ExecutionScope::Windows { .. })
                && let Some(first) = multi_surface_layout
                    .as_ref()
                    .and_then(|l| l.entries.first())
                && matches!(first.kind, SurfaceKind::Window { .. })
            {
                cached_a11y_window_id = Some(first.os_id.clone());
            }
            let is_multi_surface = composite_layout.is_some() || multi_surface_layout.is_some();
            let is_all_monitors = is_multi_surface;

            let turn_display = raw_frame.as_ref().and_then(|r| r.display);
            let display_for_a11y = turn_display
                .as_ref()
                .filter(|d| d.input_space == axp_cu::InputCoordSpace::LogicalPoints);
            let mut candidates = compact_a11y
                .as_ref()
                .map(|snap| candidates_from_a11y(snap, display_for_a11y))
                .unwrap_or_default();
            if let Some(layout) = composite_layout.as_ref() {
                for cand in &mut candidates {
                    if let Some(b) = cand.bbox {
                        let mapped = layout.desktop_a11y_rect_to_composite_rects(
                            b.x.round() as i32,
                            b.y.round() as i32,
                            b.width.round() as i32,
                            b.height.round() as i32,
                        );
                        if let Some(r) = mapped.first() {
                            cand.bbox = Some(axp_cu::reactive::BoundingBox {
                                x: r.x as f32,
                                y: r.y as f32,
                                width: r.width as f32,
                                height: r.height as f32,
                            });
                        } else {
                            cand.bbox = None;
                        }
                    }
                }
            }

            let mut cursor_st = None;
            if raw_frame.is_some() || !candidates.is_empty() || self.config.cdp.enabled {
                let (active_win_res, cursor_res) =
                    tokio::join!(self.backend.active_window(), self.backend.cursor_state());
                if active_win.is_none() {
                    active_win = active_win_res.ok().flatten();
                }
                cursor_st = cursor_res.ok().flatten();
            }

            // Run CDP extraction BEFORE masking, OCR, and JPEG encoding so password rects are included.
            let mut cdp_secure_rects: Vec<axp_cu::Rect> = Vec::new();
            let mut cdp_inspected = false;
            if !is_all_monitors
                && self.config.cdp.enabled
                && let Some(win) = active_win.as_ref()
                && let Some(cdp) = crate::cdp::try_extract_cdp_candidates(
                    &self.config.cdp,
                    win,
                    raw_a11y.as_ref(),
                    turn_display.as_ref(),
                )
                .await
            {
                cdp_inspected = true;
                let summary = cdp.sanitized_summary().to_string();
                cdp_secure_rects = cdp.secure_rects;
                candidates.extend(cdp.candidates);
                if !summary.is_empty() {
                    match observation.a11y_json.as_mut() {
                        Some(existing) if !existing.is_empty() => {
                            existing.push('\n');
                            existing.push_str(&summary);
                        }
                        _ => {
                            observation.a11y_json = Some(summary);
                        }
                    }
                }
            }

            // Snapshot previous turn's structural hash BEFORE the progressive pre-pass overwrites it.
            let prev_structural_hash = last_structural_hash;

            // Progressive Local System-1 Fast Pre-Pass: evaluate local A11y+CDP candidates
            // BEFORE heavy visual encoding (secure masking, JPEG, Base64, OCR, full analyze_scene).
            let is_guide = self.mode == ExecutionMode::Guide;
            let mut progressive_prepass_attempted = false;
            let mut prepass_candidates_len = 0usize;
            let mut prepass_hit = false;
            let mut prepass_frame_hash: Option<u64> = None;
            let mut prepass_frame_dims: Option<(u32, u32)> = None;
            let mut system1_actions = None;
            if self.config.progressive_perception
                && !is_guide
                && self.config.system1_provider.is_none()
                && run_state.active_directive.is_none()
                && !candidates.is_empty()
                && let Some(controller) = &self.tiered
            {
                if active_win.is_none() {
                    active_win = self.backend.active_window().await.ok().flatten();
                }
                if let Some(win) = &active_win {
                    if prev_window_info
                        .as_ref()
                        .is_some_and(|prev| window_identity_changed(prev, win))
                    {
                        run_state.on_window_changed();
                        prev_a11y_snapshot = None;
                    }
                    prev_window_info = Some(win.clone());
                }

                let turn_struct_hash =
                    compute_structural_hash(raw_frame.as_deref(), active_win.as_ref(), a11y_count)
                        .or(last_structural_hash);
                last_structural_hash = turn_struct_hash;

                let mut foreground_modal_bounds = None;
                let mut modal_text_context = String::new();
                let scene_input = SceneInput {
                    frame: None,
                    active_window: active_win.as_ref(),
                    cursor: cursor_st.as_ref(),
                    dirty_rects: &[],
                };
                let scene =
                    analyze_scene(&scene_input, candidates.clone(), &SceneConfig::default());
                let compact_scene = scene.to_compact_lines(8);
                if !compact_scene.is_empty() {
                    observation.scene_lines = Some(compact_scene);
                }
                observation.modal_detected = scene.modal_detected;
                if let Some(modal_region) = scene
                    .regions
                    .iter()
                    .find(|r| r.kind == RegionKind::ForegroundModal)
                {
                    foreground_modal_bounds = Some(modal_region.bounds);
                    let mut modal_labels = Vec::new();
                    for cid in &modal_region.candidate_ids {
                        if let Some(label) = scene
                            .candidates
                            .iter()
                            .find(|c| &c.id == cid)
                            .and_then(|c| c.label.as_deref())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        {
                            modal_labels.push(label.to_string());
                        }
                    }
                    modal_text_context = modal_labels.join(" ");
                }
                let prepass_candidates = scene.candidates;
                prepass_frame_dims = raw_frame.as_ref().map(|raw| {
                    CoordTransform::new(raw.display, (raw.width, raw.height)).model_screen_dims()
                });
                let raw_frame_hash = raw_frame.as_ref().map(|r| fnv1a_hash(&r.bytes));
                let prompt_type_payload = extract_prompt_type_payload(trimmed);
                let dead_end_keys: std::collections::HashSet<String> = run_state
                    .dead_ends
                    .iter()
                    .filter(|d| d.structural_hash == turn_struct_hash)
                    .map(|d| d.action_key.clone())
                    .collect();
                {
                    let mut ctx_guard = self.system1_ctx.write().unwrap_or_else(|e| e.into_inner());
                    *ctx_guard = System1TurnContext {
                        structural_hash: turn_struct_hash,
                        dead_end_keys,
                        foreground_modal_bounds,
                        modal_text_context,
                        prompt_type_payload: prompt_type_payload.clone(),
                        display: turn_display,
                    };
                }

                progressive_prepass_attempted = true;
                prepass_candidates_len = candidates.len();

                let mut policy_state = PolicyState::new(trimmed);
                if let Some(raw) = raw_frame.as_deref() {
                    policy_state = policy_state.with_frame(raw);
                }
                if let Some(snap) = compact_a11y.as_ref() {
                    policy_state = policy_state.with_a11y(snap);
                }
                if let Some(win) = active_win.as_ref() {
                    policy_state = policy_state.with_active_window(win);
                }
                if let Ok(outcome) = controller.step(&policy_state, &prepass_candidates).await {
                    match outcome {
                        TieredOutcome::Act {
                            tier,
                            candidate,
                            decision,
                            ..
                        } => {
                            let mapped = candidate_to_actions_for_display(
                                &candidate,
                                turn_display.as_ref(),
                                prompt_type_payload.as_deref(),
                            );
                            if !mapped.is_empty() {
                                let mut drifted = false;
                                if !is_all_monitors
                                    && (self.backend.is_native_os() || self.screen_hub.is_some())
                                    && self.mode != ExecutionMode::DryRun
                                    && let Some(obs_frame) = raw_frame.as_ref()
                                {
                                    let check_frame: Option<Arc<RawFrame>> = match self
                                        .screen_hub
                                        .as_ref()
                                        .and_then(|hub| {
                                            hub.latest_since(observe_started_at).filter(|st| {
                                                st.last_verified_at > observe_started_at
                                            })
                                        })
                                        .and_then(|st| st.frame)
                                        .map(|f| Arc::clone(&f.frame))
                                    {
                                        Some(f) => Some(f),
                                        None => match &turn_scope {
                                            ExecutionScope::BackgroundWindow {
                                                window_id: wid,
                                                ..
                                            } => self
                                                .backend
                                                .capture_window_raw(wid)
                                                .await
                                                .ok()
                                                .flatten()
                                                .map(Arc::new),
                                            _ => match resolved_monitor_id.as_deref() {
                                                Some(id) => self
                                                    .backend
                                                    .capture_monitor_raw(id)
                                                    .await
                                                    .ok()
                                                    .flatten()
                                                    .map(Arc::new),
                                                None => self
                                                    .backend
                                                    .capture_raw()
                                                    .await
                                                    .ok()
                                                    .flatten()
                                                    .map(Arc::new),
                                            },
                                        },
                                    };
                                    if let Some(check) = check_frame.as_ref() {
                                        let tf = CoordTransform::new(
                                            obs_frame.display,
                                            (obs_frame.width, obs_frame.height),
                                        );
                                        let max_x = obs_frame.width.saturating_sub(1);
                                        let max_y = obs_frame.height.saturating_sub(1);
                                        let (px, py) = match mapped.first() {
                                            Some(
                                                Action::Click { x, y, .. }
                                                | Action::Scroll { x, y, .. },
                                            ) => tf.input_to_frame_px(*x, *y).unwrap_or((
                                                obs_frame.width / 2,
                                                obs_frame.height / 2,
                                            )),
                                            Some(Action::Drag { from_x, from_y, .. }) => {
                                                tf.input_to_frame_px(*from_x, *from_y).unwrap_or((
                                                    obs_frame.width / 2,
                                                    obs_frame.height / 2,
                                                ))
                                            }
                                            _ => candidate
                                                .bbox
                                                .map(|b| {
                                                    let cx = (b.x + b.width * 0.5).round().max(0.0)
                                                        as u32;
                                                    let cy = (b.y + b.height * 0.5).round().max(0.0)
                                                        as u32;
                                                    (cx.min(max_x), cy.min(max_y))
                                                })
                                                .unwrap_or((
                                                    obs_frame.width / 2,
                                                    obs_frame.height / 2,
                                                )),
                                        };
                                        if let Ok(res) = verify_patch(
                                            obs_frame,
                                            check,
                                            px.min(max_x),
                                            py.min(max_y),
                                            PatchVerifyConfig::default(),
                                        ) && !res.unchanged
                                        {
                                            drifted = true;
                                            let target_label = candidate
                                                .label
                                                .clone()
                                                .unwrap_or_else(|| candidate.id.clone());
                                            let reason = format!(
                                                "screen drifted before act (changed_ratio={:.3}, max_delta={})",
                                                res.changed_ratio, res.max_delta
                                            );
                                            self.emit_trace(TraceEvent::DriftDetected {
                                                turn,
                                                target_label,
                                                reason,
                                                timestamp_ms: now_timestamp_ms(),
                                            });
                                            if let Some(logger) = &self.trajectory_logger {
                                                let _ = logger.append(&TrajectoryRecord {
                                                    step: turn as u64,
                                                    goal: trimmed.to_string(),
                                                    frame_hash: raw_frame_hash,
                                                    frame_dims: prepass_frame_dims,
                                                    candidates: prepass_candidates.clone(),
                                                    chosen_id: Some(candidate.id.clone()),
                                                    tier,
                                                    escalated: true,
                                                    changed: Some(true),
                                                    changed_ratio: Some(res.changed_ratio),
                                                    latency_ms: decision.latency_ms,
                                                });
                                            }
                                        }
                                    }
                                }
                                if !drifted {
                                    candidates = prepass_candidates;
                                    prepass_frame_hash = raw_frame_hash;
                                    last_frame_hash = raw_frame_hash;
                                    prepass_hit = true;
                                    system1_actions = Some((
                                        mapped,
                                        format!("system1-policy ({tier:?})"),
                                        tier,
                                        Some(candidate.id),
                                        decision.latency_ms,
                                    ));
                                }
                            }
                        }
                        TieredOutcome::Done { tier, decision, .. } => {
                            candidates = prepass_candidates;
                            prepass_frame_hash = raw_frame_hash;
                            last_frame_hash = raw_frame_hash;
                            prepass_hit = true;
                            system1_actions = Some((
                                vec![Action::Done {
                                    summary: "goal completed by System-1 policy".into(),
                                }],
                                format!("system1-policy ({tier:?})"),
                                tier,
                                None,
                                decision.latency_ms,
                            ));
                        }
                        TieredOutcome::Escalate { .. } => {}
                    }
                }
            }

            let (frame_hash, frame_dims) = if prepass_hit {
                prev_scene_frame = None;
                let wm = run_state.render_prompt_window(last_structural_hash);
                if !wm.is_empty() {
                    observation.working_memory = Some(wm);
                }
                on_event(&RunEvent::TurnStarted {
                    turn,
                    has_screen: false,
                    a11y_nodes: a11y_count,
                });
                turns_started.fetch_add(1, Ordering::Relaxed);
                self.emit_trace(TraceEvent::TurnStarted {
                    turn,
                    structural_hash: last_structural_hash,
                    timestamp_ms: now_timestamp_ms(),
                });
                if let Some(m) = monitor.as_ref() {
                    m.disarm_cursor_drift();
                }
                if !Self::is_background_window_for(&turn_scope)
                    && self.mode != ExecutionMode::DryRun
                {
                    let _ = self.ensure_non_gliderun_focus(&prompt_lower).await;
                }
                (prepass_frame_hash, prepass_frame_dims)
            } else {
                // Determine if any configured provider may send frames remotely.
                let primary_remote = crate::secure_mask::is_remote_provider(
                    &self.provider,
                    providers_cfg_once.as_ref(),
                );
                let fallback_remote = self.config.fallback_provider.as_ref().is_some_and(|s| {
                    crate::secure_mask::is_remote_provider(s, providers_cfg_once.as_ref())
                });
                let system1_remote = self.config.system1_provider.as_deref().is_some_and(|p| {
                    ProviderSpec::parse(p)
                        .map(|s| {
                            crate::secure_mask::is_remote_provider(&s, providers_cfg_once.as_ref())
                        })
                        .unwrap_or(true)
                });
                let any_remote = primary_remote || fallback_remote || system1_remote;
                let is_native_os = self.backend.is_native_os();

                let raw_dims = raw_frame
                    .as_ref()
                    .map(|r| (r.width, r.height))
                    .or_else(|| fallback_frame.as_ref().and_then(|f| f.width.zip(f.height)));
                let secure_rects_px = if self.config.privacy.mask_secure_fields {
                    if let Some(layout) = composite_layout.as_ref() {
                        crate::secure_mask::collect_secure_rects_composite(
                            layout,
                            focused_node.as_ref(),
                            raw_a11y.as_ref(),
                        )
                    } else {
                        crate::secure_mask::collect_secure_rects_px(
                            focused_node.as_ref(),
                            raw_a11y.as_ref(),
                            &cdp_secure_rects,
                            turn_display.as_ref(),
                            raw_dims,
                        )
                    }
                } else {
                    Vec::new()
                };
                let any_secure_field = self.config.privacy.mask_secure_fields
                    && crate::secure_mask::has_any_secure_field(
                        focused_node.as_ref(),
                        raw_a11y.as_ref(),
                        &cdp_secure_rects,
                    );

                // Compute unmasked structural hash BEFORE applying mask overlay so masked secure
                // pixels do not falsely compare different against unmasked prev_structural_hash.
                let current_structural_hash =
                    compute_structural_hash(raw_frame.as_deref(), active_win.as_ref(), a11y_count);

                let mut held_frame = false;
                let truncation_decision = crate::secure_mask::evaluate_truncation_fail_closed(
                    &crate::secure_mask::TruncationContext {
                        raw_a11y_present: a11y_tree_ok,
                        raw_a11y_truncated: raw_a11y.as_ref().is_some_and(|r| r.truncated),
                        cdp_inspected,
                        focused_probe_ok,
                        focused_node: focused_node.as_ref(),
                        active_window_title: active_win.as_ref().map(|w| w.title.as_str()),
                        active_window_app: active_win.as_ref().and_then(|w| w.app_name.as_deref()),
                        active_window_safe_for_degraded_a11y:
                            crate::secure_mask::is_active_window_safe_for_degraded_a11y(
                                active_win.as_ref(),
                            ),
                    },
                );
                if any_remote
                    && is_native_os
                    && self.config.privacy.fail_closed_remote_frames
                    && let crate::secure_mask::TruncationDecision::FailClosed(reason) =
                        truncation_decision
                {
                    held_frame = true;
                    self.emit_trace(TraceEvent::SecureFieldMasked {
                        turn,
                        masked_rects: 0,
                        held_frame: true,
                        reason: reason.into(),
                        timestamp_ms: now_timestamp_ms(),
                    });
                }
                let mut mask_overlay = crate::secure_mask::MaskedFrameOverlay::default();
                if held_frame {
                    // already handled above
                } else if any_remote
                    && is_native_os
                    && raw_frame.is_none()
                    && fallback_frame.is_some()
                    && any_secure_field
                {
                    held_frame = true;
                    self.emit_trace(TraceEvent::SecureFieldMasked {
                        turn,
                        masked_rects: secure_rects_px.len(),
                        held_frame: true,
                        reason: "fallback_frame_secure_field".into(),
                        timestamp_ms: now_timestamp_ms(),
                    });
                } else if let Some(raw) = raw_frame.as_ref()
                    && !secure_rects_px.is_empty()
                {
                    mask_overlay = crate::secure_mask::MaskedFrameOverlay::from_rects(
                        raw.width,
                        raw.height,
                        &secure_rects_px,
                        self.config.privacy.mask_padding_px,
                    );
                    if !mask_overlay.is_empty() {
                        self.emit_trace(TraceEvent::SecureFieldMasked {
                            turn,
                            masked_rects: mask_overlay.rect_count(),
                            held_frame: false,
                            reason: "masked_raw_frame".into(),
                            timestamp_ms: now_timestamp_ms(),
                        });
                    }
                }

                let a11y_truncated = raw_a11y.as_ref().is_some_and(|r| r.truncated);
                let skip_followup_jpeg = !held_frame
                    && should_skip_followup_vision(
                        self.config.progressive_perception,
                        turn,
                        prev_turn_a11y_clean,
                        run_state.recovery_level,
                        self.mode,
                        &turn_scope,
                        a11y_count,
                        a11y_truncated,
                        prev_structural_hash,
                        current_structural_hash,
                    );

                // Encode JPEG AFTER masking (and only when not held or skipped as a clean A11y follow-up).
                let mut frame_hash = None;
                if skip_followup_jpeg {
                    if let Some(raw) = raw_frame.as_ref() {
                        let (mw, mh) = CoordTransform::new(raw.display, (raw.width, raw.height))
                            .model_screen_dims();
                        observation.screen_width = Some(mw);
                        observation.screen_height = Some(mh);
                    } else if let Some(fb) = fallback_frame.as_ref() {
                        observation.screen_width = fb.width;
                        observation.screen_height = fb.height;
                    }
                    observation.screen_base64 = None;
                } else if !held_frame {
                    if let Some(raw) = raw_frame.as_ref() {
                        let raw_arc = Arc::clone(raw);
                        let overlay_for_encode = mask_overlay.clone();
                        if let Ok(Ok(encoded)) = tokio::task::spawn_blocking(move || {
                            overlay_for_encode.encode_resized_jpeg(&raw_arc, 1280, 75)
                        })
                        .await
                            && !encoded.bytes.is_empty()
                        {
                            let h_val = fnv1a_hash(&encoded.bytes);
                            frame_hash = Some(h_val);
                            if last_frame_hash == Some(h_val) && !history.is_empty() {
                                observation.screen_unchanged = true;
                            }
                            let (mw, mh) =
                                CoordTransform::new(raw.display, (raw.width, raw.height))
                                    .model_screen_dims();
                            observation.screen_width = Some(mw);
                            observation.screen_height = Some(mh);
                            observation.screen_mime = Some(encoded.mime_type);
                            observation.screen_base64 = Some(
                                base64::engine::general_purpose::STANDARD.encode(&encoded.bytes),
                            );
                        }
                    } else if let Some(fb) = fallback_frame.as_ref()
                        && !fb.bytes.is_empty()
                    {
                        let h_val = fnv1a_hash(&fb.bytes);
                        frame_hash = Some(h_val);
                        if last_frame_hash == Some(h_val) && !history.is_empty() {
                            observation.screen_unchanged = true;
                        }
                        observation.screen_width = fb.width;
                        observation.screen_height = fb.height;
                        observation.screen_mime = Some(fb.mime_type.clone());
                        observation.screen_base64 =
                            Some(base64::engine::general_purpose::STANDARD.encode(&fb.bytes));
                    }
                }
                if !skip_followup_jpeg {
                    last_frame_hash = frame_hash;
                }

                let wm = run_state.render_prompt_window(last_structural_hash);
                if !wm.is_empty() {
                    observation.working_memory = Some(wm);
                }
                let has_screen = observation.screen_base64.is_some();
                let frame_dims = observation.screen_width.zip(observation.screen_height);
                on_event(&RunEvent::TurnStarted {
                    turn,
                    has_screen,
                    a11y_nodes: a11y_count,
                });
                turns_started.fetch_add(1, Ordering::Relaxed);
                self.emit_trace(TraceEvent::TurnStarted {
                    turn,
                    structural_hash: last_structural_hash,
                    timestamp_ms: now_timestamp_ms(),
                });

                // Compute zero-copy surface DirtyRects BEFORE OCR so OcrResultCache can perform
                // DirtyRect-aware PartialReuse and analyze_scene reuses the same rects.
                let dirty_rects = match raw_frame.as_ref() {
                    Some(frame) => {
                        let surface_key = scene_surface_key(
                            composite_layout.as_ref(),
                            multi_surface_layout.as_ref(),
                            resolved_monitor_id.as_deref(),
                        );
                        let prev = prev_scene_frame.take();
                        let pixel_count = u64::from(frame.width) * u64::from(frame.height);
                        let curr_arc = Arc::clone(frame);
                        let (rects, curr_frame) = if pixel_count > 1_000_000 {
                            let key_for_task = surface_key.clone();
                            tokio::task::spawn_blocking(move || {
                                let prev_ref = prev.as_ref().map(|(k, f)| (k.as_str(), f.as_ref()));
                                let rects = crate::perception::compute_surface_frame_delta(
                                    prev_ref,
                                    &key_for_task,
                                    curr_arc.as_ref(),
                                );
                                (rects, curr_arc)
                            })
                            .await
                            .unwrap_or_else(|_| (Vec::new(), Arc::clone(frame)))
                        } else {
                            let prev_ref = prev.as_ref().map(|(k, f)| (k.as_str(), f.as_ref()));
                            let rects = crate::perception::compute_surface_frame_delta(
                                prev_ref,
                                &surface_key,
                                curr_arc.as_ref(),
                            );
                            (rects, curr_arc)
                        };
                        prev_scene_frame = Some((surface_key, curr_frame));
                        rects
                    }
                    None => {
                        prev_scene_frame = None;
                        Vec::new()
                    }
                };

                // Build ActionCandidates from a11y + cached pure-Rust local OCR (axp-cu) on masked frame.
                if !held_frame
                    && !skip_followup_jpeg
                    && let (Some(ocr), Some(raw)) = (&ocr_engine, raw_frame.as_ref())
                {
                    let masked_for_ocr = mask_overlay.mask_arc(raw);
                    let ocr_frame_hash =
                        frame_hash.unwrap_or_else(|| axp_cu::hash_frame(&masked_for_ocr.bytes));
                    let ocr_window_id = active_win.as_ref().and_then(|w| w.window_id.as_deref());
                    candidates = run_cached_ocr(
                        &self.ocr_cache,
                        ocr.as_ref(),
                        masked_for_ocr.as_ref(),
                        candidates,
                        ocr_frame_hash,
                        ocr_window_id,
                        &dirty_rects,
                    )
                    .await;
                }

                if let Some(m) = monitor.as_ref() {
                    m.disarm_cursor_drift();
                }
                if !Self::is_background_window_for(&turn_scope)
                    && !matches!(self.mode, ExecutionMode::DryRun | ExecutionMode::Guide)
                {
                    let _ = self.ensure_non_gliderun_focus(&prompt_lower).await;
                }
                let mut foreground_modal_bounds = None;
                let mut modal_text_context = String::new();
                if let Some(layout) = composite_layout.as_ref() {
                    let summary = layout.composite_prompt_summary();
                    match observation.a11y_json.as_mut() {
                        Some(existing) if !existing.is_empty() => {
                            existing.push('\n');
                            existing.push_str(&summary);
                        }
                        _ => {
                            observation.a11y_json = Some(summary);
                        }
                    }
                }
                let a11y_key = a11y_surface_key(
                    &turn_scope,
                    active_win.as_ref(),
                    cached_a11y_window_id.as_deref(),
                );
                if observation.a11y_json.is_some() {
                    if let Some(surface_key) = a11y_key.as_deref() {
                        if let Some(delta_line) = summarize_a11y_delta_for_turn(
                            &mut prev_a11y_snapshot,
                            surface_key,
                            turn as u64,
                            compact_a11y.as_ref(),
                        ) && let Some(existing) = observation.a11y_json.as_mut()
                        {
                            existing.push('\n');
                            existing.push_str(&delta_line);
                        }
                    } else {
                        prev_a11y_snapshot = None;
                    }
                } else {
                    prev_a11y_snapshot = None;
                }
                if raw_frame.is_some() || !candidates.is_empty() {
                    let scene_active_win = match (composite_layout.as_ref(), active_win.as_ref()) {
                        (Some(layout), Some(w)) => {
                            let mut mapped_win = w.clone();
                            if let Some(b) = w.bounds {
                                mapped_win.bounds = layout
                                    .desktop_a11y_rect_to_composite_rects(
                                        b.x,
                                        b.y,
                                        b.width as i32,
                                        b.height as i32,
                                    )
                                    .into_iter()
                                    .next();
                            }
                            Some(mapped_win)
                        }
                        (_, w) => w.cloned(),
                    };
                    let scene_cursor = match (composite_layout.as_ref(), cursor_st.as_ref()) {
                        (Some(layout), Some(c)) => layout
                            .desktop_point_to_composite_px(c.x, c.y)
                            .map(|(cx, cy)| {
                                let mut mapped_c = *c;
                                mapped_c.x = cx.round() as i32;
                                mapped_c.y = cy.round() as i32;
                                mapped_c
                            }),
                        (_, c) => c.cloned(),
                    };
                    let scene_input = SceneInput {
                        frame: raw_frame.as_deref(),
                        active_window: scene_active_win.as_ref(),
                        cursor: scene_cursor.as_ref(),
                        dirty_rects: &dirty_rects,
                    };
                    let scene = analyze_scene(&scene_input, candidates, &SceneConfig::default());
                    let compact_scene = scene.to_compact_lines(8);
                    if !compact_scene.is_empty() {
                        observation.scene_lines = Some(compact_scene);
                    }
                    observation.modal_detected = scene.modal_detected;
                    if let Some(modal_region) = scene
                        .regions
                        .iter()
                        .find(|r| r.kind == RegionKind::ForegroundModal)
                    {
                        foreground_modal_bounds = Some(modal_region.bounds);
                        let mut modal_labels = Vec::new();
                        for cid in &modal_region.candidate_ids {
                            if let Some(label) = scene
                                .candidates
                                .iter()
                                .find(|c| &c.id == cid)
                                .and_then(|c| c.label.as_deref())
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                            {
                                modal_labels.push(label.to_string());
                            }
                        }
                        modal_text_context = modal_labels.join(" ");
                    }
                    candidates = scene.candidates;
                }
                if active_win.is_none() {
                    active_win = self.backend.active_window().await.ok().flatten();
                }
                if let Some(win) = &active_win {
                    if prev_window_info
                        .as_ref()
                        .is_some_and(|prev| window_identity_changed(prev, win))
                    {
                        run_state.on_window_changed();
                        prev_a11y_snapshot = None;
                    }
                    prev_window_info = Some(win.clone());
                }

                let turn_struct_hash =
                    compute_structural_hash(raw_frame.as_deref(), active_win.as_ref(), a11y_count)
                        .or(last_structural_hash);
                last_structural_hash = turn_struct_hash;

                let prompt_type_payload = extract_prompt_type_payload(trimmed);
                let dead_end_keys: std::collections::HashSet<String> = run_state
                    .dead_ends
                    .iter()
                    .filter(|d| d.structural_hash == turn_struct_hash)
                    .map(|d| d.action_key.clone())
                    .collect();
                {
                    let mut ctx_guard = self.system1_ctx.write().unwrap_or_else(|e| e.into_inner());
                    *ctx_guard = System1TurnContext {
                        structural_hash: turn_struct_hash,
                        dead_end_keys,
                        foreground_modal_bounds,
                        modal_text_context,
                        prompt_type_payload: prompt_type_payload.clone(),
                        display: turn_display,
                    };
                }

                // Non-autoregressive System-1 policy evaluation via axp-cu-reactive TieredController.
                // Skip if the progressive pre-pass already ran on the same candidate set.
                if let Some(controller) = &self.tiered
                    && !candidates.is_empty()
                    && run_state.active_directive.is_none()
                    && (!progressive_prepass_attempted || candidates.len() > prepass_candidates_len)
                {
                    let mut policy_state = PolicyState::new(trimmed);
                    if let Some(raw) = raw_frame.as_deref() {
                        policy_state = policy_state.with_frame(raw);
                    }
                    if let Some(snap) = compact_a11y.as_ref() {
                        policy_state = policy_state.with_a11y(snap);
                    }
                    if let Some(win) = active_win.as_ref() {
                        policy_state = policy_state.with_active_window(win);
                    }
                    if let Ok(outcome) = controller.step(&policy_state, &candidates).await {
                        match outcome {
                            TieredOutcome::Act {
                                tier,
                                candidate,
                                decision,
                                ..
                            } => {
                                let mapped = candidate_to_actions_for_display(
                                    &candidate,
                                    turn_display.as_ref(),
                                    prompt_type_payload.as_deref(),
                                );
                                let mapped = if self.mode == ExecutionMode::Guide {
                                    convert_tier1_for_guide(mapped, &candidate).unwrap_or_default()
                                } else {
                                    mapped
                                };
                                if !mapped.is_empty() {
                                    let mut drifted = false;
                                    if !is_all_monitors
                                        && (self.backend.is_native_os()
                                            || self.screen_hub.is_some())
                                        && !matches!(
                                            self.mode,
                                            ExecutionMode::DryRun | ExecutionMode::Guide
                                        )
                                        && let Some(obs_frame) = raw_frame.as_ref()
                                    {
                                        let check_frame: Option<Arc<RawFrame>> = match self
                                            .screen_hub
                                            .as_ref()
                                            .and_then(|hub| {
                                                hub.latest_since(observe_started_at).filter(|st| {
                                                    st.last_verified_at > observe_started_at
                                                })
                                            })
                                            .and_then(|st| st.frame)
                                            .map(|f| Arc::clone(&f.frame))
                                        {
                                            Some(f) => Some(f),
                                            None => match &turn_scope {
                                                ExecutionScope::BackgroundWindow {
                                                    window_id: wid,
                                                    ..
                                                } => self
                                                    .backend
                                                    .capture_window_raw(wid)
                                                    .await
                                                    .ok()
                                                    .flatten()
                                                    .map(Arc::new),
                                                _ => match resolved_monitor_id.as_deref() {
                                                    Some(id) => self
                                                        .backend
                                                        .capture_monitor_raw(id)
                                                        .await
                                                        .ok()
                                                        .flatten()
                                                        .map(Arc::new),
                                                    None => self
                                                        .backend
                                                        .capture_raw()
                                                        .await
                                                        .ok()
                                                        .flatten()
                                                        .map(Arc::new),
                                                },
                                            },
                                        };
                                        if let Some(check) = check_frame.as_ref() {
                                            let tf = CoordTransform::new(
                                                obs_frame.display,
                                                (obs_frame.width, obs_frame.height),
                                            );
                                            let max_x = obs_frame.width.saturating_sub(1);
                                            let max_y = obs_frame.height.saturating_sub(1);
                                            let (px, py) = match mapped.first() {
                                                Some(
                                                    Action::Click { x, y, .. }
                                                    | Action::Scroll { x, y, .. },
                                                ) => tf.input_to_frame_px(*x, *y).unwrap_or((
                                                    obs_frame.width / 2,
                                                    obs_frame.height / 2,
                                                )),
                                                Some(Action::Drag { from_x, from_y, .. }) => tf
                                                    .input_to_frame_px(*from_x, *from_y)
                                                    .unwrap_or((
                                                        obs_frame.width / 2,
                                                        obs_frame.height / 2,
                                                    )),
                                                _ => candidate
                                                    .bbox
                                                    .map(|b| {
                                                        let cx =
                                                            (b.x + b.width * 0.5).round().max(0.0)
                                                                as u32;
                                                        let cy =
                                                            (b.y + b.height * 0.5).round().max(0.0)
                                                                as u32;
                                                        (cx.min(max_x), cy.min(max_y))
                                                    })
                                                    .unwrap_or((
                                                        obs_frame.width / 2,
                                                        obs_frame.height / 2,
                                                    )),
                                            };
                                            if let Ok(res) = verify_patch(
                                                obs_frame,
                                                check,
                                                px.min(max_x),
                                                py.min(max_y),
                                                PatchVerifyConfig::default(),
                                            ) && !res.unchanged
                                            {
                                                drifted = true;
                                                let target_label = candidate
                                                    .label
                                                    .clone()
                                                    .unwrap_or_else(|| candidate.id.clone());
                                                let reason = format!(
                                                    "screen drifted before act (changed_ratio={:.3}, max_delta={})",
                                                    res.changed_ratio, res.max_delta
                                                );
                                                self.emit_trace(TraceEvent::DriftDetected {
                                                    turn,
                                                    target_label,
                                                    reason,
                                                    timestamp_ms: now_timestamp_ms(),
                                                });
                                                if let Some(logger) = &self.trajectory_logger {
                                                    let _ = logger.append(&TrajectoryRecord {
                                                        step: turn as u64,
                                                        goal: trimmed.to_string(),
                                                        frame_hash,
                                                        frame_dims,
                                                        candidates: candidates.clone(),
                                                        chosen_id: Some(candidate.id.clone()),
                                                        tier,
                                                        escalated: true,
                                                        changed: Some(true),
                                                        changed_ratio: Some(res.changed_ratio),
                                                        latency_ms: decision.latency_ms,
                                                    });
                                                }
                                            }
                                        }
                                    }
                                    if !drifted {
                                        system1_actions = Some((
                                            mapped,
                                            format!("system1-policy ({tier:?})"),
                                            tier,
                                            Some(candidate.id),
                                            decision.latency_ms,
                                        ));
                                    }
                                }
                            }
                            TieredOutcome::Done { tier, decision, .. } => {
                                system1_actions = Some((
                                    vec![Action::Done {
                                        summary: "goal completed by System-1 policy".into(),
                                    }],
                                    format!("system1-policy ({tier:?})"),
                                    tier,
                                    None,
                                    decision.latency_ms,
                                ));
                            }
                            TieredOutcome::Escalate { .. } => {}
                        }
                    }
                }

                (frame_hash, frame_dims)
            };

            turns_completed = turn;
            let mut finished = false;

            if let Some((actions, step_source, tier_used, chosen_id, latency_ms)) = system1_actions
            {
                on_event(&RunEvent::Planned {
                    turn,
                    source: step_source,
                    count: actions.len(),
                });

                if actions.is_empty() {
                    if let Some(logger) = &self.trajectory_logger {
                        let _ = logger.append(&TrajectoryRecord {
                            step: turn as u64,
                            goal: trimmed.to_string(),
                            frame_hash,
                            frame_dims,
                            candidates,
                            chosen_id,
                            tier: tier_used,
                            escalated: false,
                            changed: None,
                            changed_ratio: None,
                            latency_ms,
                        });
                    }
                    break;
                }

                let mut turn_changed: Option<bool> = None;
                let mut turn_changed_ratio: Option<f32> = None;
                let mut last_post_frame: Option<Arc<RawFrame>> = raw_frame.clone();
                let actions_len = actions.len();
                let (fw, fh) = frame_dims.unwrap_or((1280, 720));
                run_state.phase = RunPhase::Executing;
                self.emit_trace(TraceEvent::PhaseChanged {
                    turn,
                    phase: run_state.phase,
                    recovery_level: run_state.recovery_level,
                    timestamp_ms: now_timestamp_ms(),
                });

                for (idx, action) in actions.into_iter().enumerate() {
                    if self.cancel_signal.is_cancelled() {
                        let _ = self.backend.release_all_inputs().await;
                        return Err(GlideError::Cancelled);
                    }
                    let action = if !matches!(action, Action::Done { .. } | Action::AskUser { .. })
                    {
                        if let Some(layout) = multi_surface_layout.as_ref() {
                            if let Some(sref) = extract_action_surface_ref(&action)
                                && let Some(entry) = layout.resolve(Some(sref))
                            {
                                last_acted_surface_id = Some(entry.os_id.clone());
                                if matches!(
                                    action,
                                    Action::Click { .. }
                                        | Action::A11yInvoke { .. }
                                        | Action::A11ySetValue { .. }
                                ) && matches!(
                                    &turn_scope,
                                    ExecutionScope::Windows {
                                        allow_focus_fallback: false,
                                        ..
                                    }
                                ) && cached_a11y_window_id.as_deref()
                                    != Some(entry.os_id.as_str())
                                {
                                    let _ = tokio::time::timeout(
                                        A11Y_READ_TIMEOUT,
                                        self.backend.read_a11y_for_window(&entry.os_id),
                                    )
                                    .await;
                                    cached_a11y_window_id = Some(entry.os_id.clone());
                                }
                            }
                            translate_action_from_multi_surface(layout, action)
                        } else if let Some(layout) = composite_layout.as_ref() {
                            translate_action_from_composite(layout, action)
                        } else if let Some(mon) = single_monitor.as_ref()
                            && matches!(action, Action::Annotate { .. })
                        {
                            let mut action = action;
                            if let Action::Annotate { surface, .. } = &mut action
                                && surface.is_none()
                            {
                                *surface = Some(format!("monitor:{}", mon.id));
                            }
                            action
                        } else {
                            action
                        }
                    } else {
                        action
                    };
                    let focused = if matches!(action, Action::TypeText { .. }) {
                        tokio::time::timeout(FOCUSED_NODE_TIMEOUT, self.backend.focused_node())
                            .await
                            .ok()
                            .and_then(Result::ok)
                            .flatten()
                    } else {
                        None
                    };
                    let planned_target = resolve_target_info_with_ocr_and_focused(
                        &action,
                        compact_a11y.as_ref(),
                        raw_a11y.as_ref(),
                        turn_display.as_ref(),
                        &candidates,
                        focused.as_ref(),
                    );
                    step_counter += 1;
                    self.emit_trace(TraceEvent::ActionPlanned {
                        turn,
                        step: step_counter,
                        dsl: format_action_human(&action, planned_target.as_ref()),
                        timestamp_ms: now_timestamp_ms(),
                    });

                    if let Action::Done { summary: text } | Action::AskUser { question: text } =
                        &action
                    {
                        let step = StepReport {
                            turn,
                            description: action.describe(),
                            safety: evaluate_action(&action, trimmed),
                            executed: self.mode != ExecutionMode::DryRun,
                            output: text.clone(),
                            action: action.clone(),
                        };
                        done_summary = Some(text.clone());
                        on_event(&RunEvent::StepCompleted(step.clone()));
                        steps.push(step);
                        finished = true;
                        break;
                    }

                    let step_started = Instant::now();
                    let needs_pre = action_needs_pre_frame(&action);
                    let exec = match self
                        .run_step(
                            turn,
                            action,
                            &approve_all,
                            &mut expected_cursor,
                            &takeover,
                            &mut last_targeted_editable_node_id,
                            &turn_scope,
                            StepSafetyInput {
                                step: step_counter,
                                prompt_context: trimmed,
                                raw_a11y: raw_a11y.as_ref(),
                                compact_a11y: compact_a11y.as_ref(),
                                active_window: active_win.as_ref(),
                                modal_detected: observation.modal_detected,
                                recent_copy_window: &mut recent_copy_window,
                                recent_typed_in_shell: (!run_state
                                    .recent_typed_in_shell
                                    .is_empty())
                                .then_some(run_state.recent_typed_in_shell.as_str()),
                                user_clarifications: &run_state.user_clarifications,
                                monitor: monitor.as_ref(),
                                reused_pre_frame: if needs_pre {
                                    last_post_frame.as_deref().cloned()
                                } else {
                                    None
                                },
                                ocr_candidates: &candidates,
                                display: turn_display.as_ref(),
                                skip_settle: false,
                                monitor_id: resolved_monitor_id.as_deref(),
                            },
                        )
                        .await
                    {
                        Ok(exec) => exec,
                        Err(GlideError::Cancelled) if takeover.load(Ordering::Relaxed) => {
                            on_event(&RunEvent::Interrupted {
                                reason: "user takeover".into(),
                            });
                            return Err(GlideError::Cancelled);
                        }
                        Err(err) => return Err(err),
                    };
                    if let Some(c) = exec.changed {
                        turn_changed = Some(turn_changed.unwrap_or(false) || c);
                        if c {
                            repeat_obs_hash = repeat_obs_hash.wrapping_add(1);
                        }
                    }
                    if let Some(r) = exec.changed_ratio {
                        turn_changed_ratio = Some(turn_changed_ratio.map_or(r, |prev| prev.max(r)));
                    }
                    if let Some(pf) = exec.post_frame {
                        last_post_frame = Some(Arc::new(pf));
                    }
                    let step = exec.step;
                    let step_action = step.action.clone();
                    let step_risk = step.safety.risk;
                    let step_block_kind = step.safety.block_kind;
                    let step_executed = step.executed;
                    let step_output = step.output.clone();
                    if step_executed && matches!(&step_action, Action::Annotate { .. }) {
                        run_state.active_directive = None;
                        guide_replans = 0;
                    }
                    if step_executed
                        && crate::safety::is_terminal_window(&SafetyContext {
                            active_window_title: active_win.as_ref().map(|w| w.title.as_str()),
                            active_window_app: active_win
                                .as_ref()
                                .and_then(|w| w.app_name.as_deref()),
                            ..SafetyContext::default()
                        })
                    {
                        match &step_action {
                            Action::TypeText { text, press_enter } => {
                                run_state.push_typed_in_shell(text, *press_enter);
                            }
                            Action::A11ySetValue { text, .. } => {
                                run_state.push_typed_in_shell(text, false);
                            }
                            _ => {}
                        }
                    }
                    let out_preview = crate::safety::sanitize_untrusted_text(&step_output, 100);
                    history.push(format!("{} => {out_preview}", step.description));
                    if history.len() > 20 {
                        history.remove(0);
                    }
                    on_event(&RunEvent::StepCompleted(step.clone()));
                    let post_win = self.backend.active_window().await.ok().flatten();
                    let post_struct_hash = compute_structural_hash(
                        last_post_frame.as_deref(),
                        post_win.as_ref(),
                        a11y_count,
                    );
                    let obs_hash = post_struct_hash.unwrap_or(repeat_obs_hash);
                    let window_changed = match (&active_win, &post_win) {
                        (Some(a), Some(b)) => window_identity_changed(a, b),
                        _ => false,
                    };
                    let step_outcome = if exec.failed {
                        StepOutcomeKind::Failed
                    } else if !step_executed {
                        StepOutcomeKind::Denied
                    } else if exec.changed == Some(false) {
                        StepOutcomeKind::NoOp
                    } else {
                        StepOutcomeKind::Succeeded
                    };
                    let step_dsl = format_action_human(&step_action, exec.target.as_ref());
                    self.emit_trace(TraceEvent::ActionExecuted {
                        turn,
                        step: step_counter,
                        dsl: step_dsl.clone(),
                        outcome: step_outcome,
                        patch_changed: exec.changed,
                        patch_delta: exec.changed_ratio,
                        latency_ms: step_started.elapsed().as_millis() as u64,
                        timestamp_ms: now_timestamp_ms(),
                    });
                    if step_executed {
                        turn_executed_count += 1;
                    }
                    if step_outcome != StepOutcomeKind::Succeeded
                        || !is_semantic_text_action(&step_action)
                    {
                        turn_all_actions_clean = false;
                    }
                    let pre_step_struct_hash = last_structural_hash;
                    run_state.record_step(JournalEntry {
                        step: steps.len(),
                        turn,
                        action_dsl: step_dsl,
                        target_summary: None,
                        risk: step_risk,
                        structural_hash_before: pre_step_struct_hash,
                        structural_hash_after: post_struct_hash,
                        patch_changed: exec.changed,
                        patch_delta: exec.changed_ratio,
                        window_before: active_win
                            .as_ref()
                            .map(|w| crate::safety::sanitize_untrusted_text(&w.title, 120)),
                        window_after: post_win
                            .as_ref()
                            .map(|w| crate::safety::sanitize_untrusted_text(&w.title, 120)),
                        latency_ms: step_started.elapsed().as_millis() as u64,
                        outcome: step_outcome,
                    });
                    if let Some(pw) = post_win.as_ref() {
                        prev_window_info = Some(pw.clone());
                        active_win = Some(pw.clone());
                    }
                    last_structural_hash = post_struct_hash;
                    last_mutation_at = Some(Instant::now());
                    steps.push(step);

                    if step_block_kind == Some(SafetyBlockKind::GuideMutationForbidden) {
                        let action_key = crate::state::normalized_action_key(&step_action);
                        run_state.record_dead_end(action_key, pre_step_struct_hash, &step_output);
                        if guide_replans < MAX_GUIDE_REPLANS {
                            guide_replans += 1;
                            run_state.active_directive = Some(crate::state::CoachDirective {
                                level: RecoveryLevel::L1Nudge,
                                reason: "guide_mutation_forbidden".into(),
                                constraint: "Guide mode is read-only. You MUST NOT mutate the desktop. Emit annotate or clear_annotations to show the user where to act, or done/ask_user.".into(),
                                bump_thinking: false,
                            });
                            self.emit_trace(TraceEvent::SupervisorDecision {
                                turn,
                                kind: "replan".to_string(),
                                level: run_state.recovery_level,
                                reason: format!(
                                    "guide_mutation_forbidden ({guide_replans}/{MAX_GUIDE_REPLANS})"
                                ),
                                timestamp_ms: now_timestamp_ms(),
                            });
                        } else {
                            run_state.phase = RunPhase::Aborted;
                            self.emit_trace(TraceEvent::SupervisorDecision {
                                turn,
                                kind: "abort".to_string(),
                                level: run_state.recovery_level,
                                reason: "guide_mutation_replan_limit_reached".to_string(),
                                timestamp_ms: now_timestamp_ms(),
                            });
                            done_summary = Some("Guide mode stopped: planner attempted mutations repeatedly instead of emitting annotations.".into());
                            finished = true;
                        }
                        break;
                    }

                    if matches!(
                        step_outcome,
                        StepOutcomeKind::Failed | StepOutcomeKind::Denied | StepOutcomeKind::NoOp
                    ) {
                        let action_key = crate::state::normalized_action_key(&step_action);
                        run_state.record_dead_end(action_key, pre_step_struct_hash, &step_output);
                        if matches!(
                            step_outcome,
                            StepOutcomeKind::Failed | StepOutcomeKind::Denied
                        ) {
                            break;
                        }
                    }

                    let cand = action_to_candidate(&step_action);
                    let remaining_in_batch = idx + 1 < actions_len;
                    match supervisor.evaluate_step(
                        &mut run_state,
                        &SupervisorStepInput {
                            action: &step_action,
                            action_candidate: cand.as_ref(),
                            frame_dims: (fw, fh),
                            obs_hash,
                            structural_hash: post_struct_hash,
                            patch_changed: exec.changed,
                            window_changed,
                            target_editable: exec.target_editable,
                            remaining_in_batch,
                        },
                    ) {
                        SupervisorOutcome::Continue => {}
                        SupervisorOutcome::FlushBatch { .. } => {
                            run_state.phase = RunPhase::Recovering;
                            self.emit_trace(TraceEvent::SupervisorDecision {
                                turn,
                                kind: "flush_batch".to_string(),
                                level: run_state.recovery_level,
                                reason: "flushing remaining batch".to_string(),
                                timestamp_ms: now_timestamp_ms(),
                            });
                            break;
                        }
                        SupervisorOutcome::Replan(reason) => {
                            run_state.phase = RunPhase::Recovering;
                            self.emit_trace(TraceEvent::SupervisorDecision {
                                turn,
                                kind: "replan".to_string(),
                                level: run_state.recovery_level,
                                reason: reason.reason,
                                timestamp_ms: now_timestamp_ms(),
                            });
                            break;
                        }
                        SupervisorOutcome::AskUser {
                            question,
                            diagnosis,
                        } => {
                            run_state.phase = RunPhase::AwaitingUser;
                            self.emit_trace(TraceEvent::SupervisorDecision {
                                turn,
                                kind: "ask_user".to_string(),
                                level: run_state.recovery_level,
                                reason: diagnosis,
                                timestamp_ms: now_timestamp_ms(),
                            });
                            done_summary = Some(question);
                            finished = true;
                            break;
                        }
                        SupervisorOutcome::Abort { reason } => {
                            run_state.phase = RunPhase::Aborted;
                            self.emit_trace(TraceEvent::SupervisorDecision {
                                turn,
                                kind: "abort".to_string(),
                                level: run_state.recovery_level,
                                reason: reason.clone(),
                                timestamp_ms: now_timestamp_ms(),
                            });
                            done_summary = Some(reason);
                            finished = true;
                            break;
                        }
                    }
                }

                if let Some(logger) = &self.trajectory_logger {
                    let _ = logger.append(&TrajectoryRecord {
                        step: turn as u64,
                        goal: trimmed.to_string(),
                        frame_hash,
                        frame_dims,
                        candidates,
                        chosen_id,
                        tier: tier_used,
                        escalated: false,
                        changed: turn_changed,
                        changed_ratio: turn_changed_ratio,
                        latency_ms,
                    });
                }
            } else {
                let conversation_history = self
                    .session
                    .as_ref()
                    .and_then(|s| s.lock().ok())
                    .map(|g| g.recent_turns(8))
                    .unwrap_or_default();
                let modal_detected = observation.modal_detected;
                let thinking_override = if run_state.recovery_level >= RecoveryLevel::L2Pivot {
                    self.config.l2_thinking_override
                } else {
                    self.config.model_thinking_override
                };
                let (turn_planner, turn_model) = if run_state.recovery_level
                    >= RecoveryLevel::L2Pivot
                    && let Some(fallback_spec) = self.config.fallback_provider.as_ref()
                {
                    self.ensure_provider_allowed(fallback_spec, providers_cfg_once.as_ref())?;
                    if let Ok((fb_planner, fb_model)) = self.planners.resolve(fallback_spec) {
                        (fb_planner, fb_model)
                    } else {
                        (planner.clone(), model.clone())
                    }
                } else {
                    (planner.clone(), model.clone())
                };
                let ctx = PlanContext {
                    prompt: trimmed.to_string(),
                    observation,
                    conversation_history,
                    thinking_override,
                    input_source,
                    session_id: self
                        .session
                        .as_ref()
                        .and_then(|s| s.lock().ok().map(|guard| guard.session_id().to_string())),
                    preferred_languages: self.config.preferred_languages.clone(),
                    response_language_policy: self.config.response_language_policy,
                };
                let (tx, mut rx) = tokio::sync::mpsc::channel::<Action>(32);
                let stream_overflow = Arc::new(AtomicBool::new(false));
                let overflow_flag = Arc::clone(&stream_overflow);
                let started = std::time::Instant::now();
                let plan_fut = async {
                    let tx = tx;
                    let res = turn_planner
                        .plan_stream(&turn_model, &ctx, &mut |act| {
                            if let Err(err) = tx.try_send(act)
                                && matches!(err, tokio::sync::mpsc::error::TrySendError::Full(_))
                                && !overflow_flag.swap(true, Ordering::Relaxed)
                            {
                                eprintln!(
                                    "warn: planner action queue full (cap=32); dropping excess streamed actions"
                                );
                            }
                        })
                        .await;
                    drop(tx);
                    res
                };
                let mut count = 0usize;
                let mut turn_changed: Option<bool> = None;
                let mut turn_changed_ratio: Option<f32> = None;
                let mut last_post_frame: Option<Arc<RawFrame>> = raw_frame.clone();
                let mut takeover_rx = monitor.as_ref().map(UserTakeoverMonitor::subscribe);
                let mut stale_aborted = false;
                let mut hub_rx = self.screen_hub.as_ref().map(|h| h.subscribe());
                let (mut watch_win_id, mut watch_frame_seq) = observed_watch;
                let observed_luma = raw_frame.as_ref().and_then(|rf| {
                    axp_cu::LumaGrid::from_raw(&rf.bytes, rf.width, rf.height, rf.format).ok()
                });
                let mut watch_armed = !Self::is_background_window_for(&turn_scope)
                    && !is_multi_surface
                    && self.screen_hub.is_some()
                    && !matches!(self.mode, ExecutionMode::DryRun | ExecutionMode::Guide)
                    && consecutive_stale_aborts < 3;
                let inner_res: GlideResult<()> = {
                    let exec_fut = async {
                        run_state.phase = RunPhase::Executing;
                        self.emit_trace(TraceEvent::PhaseChanged {
                            turn,
                            phase: run_state.phase,
                            recovery_level: run_state.recovery_level,
                            timestamp_ms: now_timestamp_ms(),
                        });
                        loop {
                            let action = tokio::select! {
                                biased;
                                _ = self.cancel_signal.cancelled() => {
                                    let _ = self.backend.release_all_inputs().await;
                                    return Err(GlideError::Cancelled);
                                }
                                changed = async {
                                    match hub_rx.as_mut() {
                                        Some(hrx) => hrx.changed().await,
                                        None => std::future::pending().await,
                                    }
                                }, if watch_armed && hub_rx.is_some() => {
                                    if changed.is_ok()
                                        && let Some(hub) = self.screen_hub.as_ref()
                                    {
                                        let st = hub.latest();
                                        let win_changed = st.active_window_id != watch_win_id;
                                        let seq_advanced = st.frame_seq > watch_frame_seq;
                                        let frame_changed = seq_advanced
                                            && match (observed_luma.as_ref(), st.frame.as_ref()) {
                                                (Some(base), Some(cur)) => {
                                                    axp_cu::LumaGrid::from_raw(
                                                        &cur.frame.bytes,
                                                        cur.frame.width,
                                                        cur.frame.height,
                                                        cur.frame.format,
                                                    )
                                                    .ok()
                                                    .map(|g| {
                                                        base.max_abs_diff(&g)
                                                            > axp_cu::DEFAULT_LUMA_THRESHOLD
                                                    })
                                                    .unwrap_or(true)
                                                }
                                                _ => true,
                                            };
                                        if win_changed || frame_changed {
                                            let reason = if win_changed {
                                                format!(
                                                    "active_window_changed ({:?} -> {:?})",
                                                    watch_win_id, st.active_window_id
                                                )
                                            } else {
                                                format!(
                                                    "frame_seq_advanced ({} -> {})",
                                                    watch_frame_seq, st.frame_seq
                                                )
                                            };
                                            stale_aborted = true;
                                            consecutive_stale_aborts =
                                                consecutive_stale_aborts.saturating_add(1);
                                            self.emit_trace(TraceEvent::StalePlanAborted {
                                                turn,
                                                reason,
                                                actions_executed: count,
                                                timestamp_ms: now_timestamp_ms(),
                                            });
                                            break;
                                        }
                                    }
                                    continue;
                                }
                                act = rx.recv() => act,
                            };
                            let Some(action) = action else {
                                break;
                            };
                            if self.cancel_signal.is_cancelled() {
                                let _ = self.backend.release_all_inputs().await;
                                return Err(GlideError::Cancelled);
                            }
                            count += 1;
                            let focused = if matches!(action, Action::TypeText { .. }) {
                                tokio::time::timeout(
                                    FOCUSED_NODE_TIMEOUT,
                                    self.backend.focused_node(),
                                )
                                .await
                                .ok()
                                .and_then(Result::ok)
                                .flatten()
                            } else {
                                None
                            };
                            let planned_target = resolve_target_info_with_ocr_and_focused(
                                &action,
                                compact_a11y.as_ref(),
                                raw_a11y.as_ref(),
                                turn_display.as_ref(),
                                &candidates,
                                focused.as_ref(),
                            );
                            if matches!(&action, Action::AskUser { .. })
                                && actions_since_ask == Some(0)
                                && !anti_ping_pong_used
                            {
                                anti_ping_pong_used = true;
                                run_state.active_directive = Some(crate::state::CoachDirective {
                                    level: crate::state::RecoveryLevel::L1Nudge,
                                    reason: "anti_ping_pong".into(),
                                    constraint: "You just asked the user and received their reply; act immediately using their answer instead of asking another question.".into(),
                                    bump_thinking: false,
                                });
                                self.emit_trace(TraceEvent::SupervisorDecision {
                                    turn,
                                    kind: "anti_ping_pong".to_string(),
                                    level: run_state.recovery_level,
                                    reason: "blocked back-to-back AskUser after user reply"
                                        .to_string(),
                                    timestamp_ms: now_timestamp_ms(),
                                });
                                break;
                            }

                            step_counter += 1;
                            self.emit_trace(TraceEvent::ActionPlanned {
                                turn,
                                step: step_counter,
                                dsl: format_action_human(&action, planned_target.as_ref()),
                                timestamp_ms: now_timestamp_ms(),
                            });

                            if let Action::Done { summary: text } = &action {
                                let step = StepReport {
                                    turn,
                                    description: action.describe(),
                                    safety: evaluate_action(&action, trimmed),
                                    executed: self.mode != ExecutionMode::DryRun,
                                    output: text.clone(),
                                    action: action.clone(),
                                };
                                done_summary = Some(text.clone());
                                on_event(&RunEvent::StepCompleted(step.clone()));
                                steps.push(step);
                                finished = true;
                                break;
                            }

                            if let Action::AskUser { question } = &action {
                                let step = StepReport {
                                    turn,
                                    description: action.describe(),
                                    safety: evaluate_action(&action, trimmed),
                                    executed: self.mode != ExecutionMode::DryRun,
                                    output: question.clone(),
                                    action: action.clone(),
                                };
                                on_event(&RunEvent::StepCompleted(step.clone()));
                                steps.push(step);
                                if let Some(handler) = &self.ask_user_handler {
                                    let req = AskUserRequest {
                                        id: format!("ask-{turn}-{count}"),
                                        question: question.clone(),
                                        diagnosis: None,
                                        turn,
                                    };
                                    let reply = self
                                        .await_ask_user(
                                            handler.as_ref(),
                                            &req,
                                            turn,
                                            monitor.as_ref(),
                                            terminal_cancel_reason,
                                            &mut on_event,
                                        )
                                        .await;
                                    match reply? {
                                        AskUserReply::Reply { text } => {
                                            self.emit_trace(TraceEvent::UserDecision {
                                                timestamp_ms: now_timestamp_ms(),
                                                turn,
                                                kind: "ask_user".to_string(),
                                                decision: "reply".to_string(),
                                                detail: Some(crate::sanitize_untrusted_text(
                                                    &text, 160,
                                                )),
                                            });
                                            run_state.on_user_clarification(question.clone(), text);
                                            actions_since_ask = Some(0);
                                            anti_ping_pong_used = false;
                                            break;
                                        }
                                        AskUserReply::ResumedAfterManualAction => {
                                            self.emit_trace(TraceEvent::UserDecision {
                                                timestamp_ms: now_timestamp_ms(),
                                                turn,
                                                kind: "ask_user".to_string(),
                                                decision: "resumed_after_manual_action".to_string(),
                                                detail: None,
                                            });
                                            run_state.on_user_clarification(
                                                question.clone(),
                                                "User adjusted the screen manually",
                                            );
                                            actions_since_ask = Some(0);
                                            anti_ping_pong_used = false;
                                            break;
                                        }
                                        AskUserReply::Cancel => {
                                            self.emit_trace(TraceEvent::UserDecision {
                                                timestamp_ms: now_timestamp_ms(),
                                                turn,
                                                kind: "ask_user".to_string(),
                                                decision: "cancel".to_string(),
                                                detail: None,
                                            });
                                            run_state.phase = RunPhase::Aborted;
                                            done_summary = Some("Cancelled by user".into());
                                            finished = true;
                                            break;
                                        }
                                    }
                                } else {
                                    done_summary = Some(question.clone());
                                    finished = true;
                                    break;
                                }
                            }

                            let step_started = Instant::now();
                            let needs_pre = action_needs_pre_frame(&action);
                            let mut skip_settle = matches!(
                                &action,
                                Action::Hotkey { .. }
                                    | Action::TypeText {
                                        press_enter: false,
                                        ..
                                    }
                            ) && !rx.is_empty();
                            // Disarm replan_watch across our own action + settle so self-inflicted
                            // screen mutations never trigger a false StalePlanAborted.
                            watch_armed = false;
                            let action = if let Some(layout) = multi_surface_layout.as_ref() {
                                if let Some(sref) = extract_action_surface_ref(&action)
                                    && let Some(entry) = layout.resolve(Some(sref))
                                {
                                    last_acted_surface_id = Some(entry.os_id.clone());
                                    if matches!(
                                        action,
                                        Action::Click { .. }
                                            | Action::A11yInvoke { .. }
                                            | Action::A11ySetValue { .. }
                                    ) && matches!(
                                        &turn_scope,
                                        ExecutionScope::Windows {
                                            allow_focus_fallback: false,
                                            ..
                                        }
                                    ) && cached_a11y_window_id.as_deref()
                                        != Some(entry.os_id.as_str())
                                    {
                                        let _ = tokio::time::timeout(
                                            A11Y_READ_TIMEOUT,
                                            self.backend.read_a11y_for_window(&entry.os_id),
                                        )
                                        .await;
                                        cached_a11y_window_id = Some(entry.os_id.clone());
                                    }
                                }
                                translate_action_from_multi_surface(layout, action)
                            } else if let Some(layout) = composite_layout.as_ref() {
                                translate_action_from_composite(layout, action)
                            } else if let Some(mon) = single_monitor.as_ref()
                                && matches!(action, Action::Annotate { .. })
                                && let Some((obs_w, obs_h)) = frame_dims
                            {
                                translate_single_monitor_annotate(action, mon, obs_w, obs_h)
                            } else {
                                action
                            };
                            let exec = self
                                .run_step(
                                    turn,
                                    action,
                                    &approve_all,
                                    &mut expected_cursor,
                                    &takeover,
                                    &mut last_targeted_editable_node_id,
                                    &turn_scope,
                                    StepSafetyInput {
                                        step: step_counter,
                                        skip_settle,
                                        prompt_context: trimmed,
                                        raw_a11y: raw_a11y.as_ref(),
                                        compact_a11y: compact_a11y.as_ref(),
                                        active_window: active_win.as_ref(),
                                        modal_detected,
                                        recent_copy_window: &mut recent_copy_window,
                                        recent_typed_in_shell: (!run_state
                                            .recent_typed_in_shell
                                            .is_empty())
                                        .then_some(run_state.recent_typed_in_shell.as_str()),
                                        user_clarifications: &run_state.user_clarifications,
                                        monitor: monitor.as_ref(),
                                        reused_pre_frame: if needs_pre && !skip_settle {
                                            last_post_frame.take().map(|a| {
                                                Arc::try_unwrap(a).unwrap_or_else(|shared| {
                                                    shared.as_ref().clone()
                                                })
                                            })
                                        } else {
                                            None
                                        },
                                        ocr_candidates: &candidates,
                                        display: turn_display.as_ref(),
                                        monitor_id: resolved_monitor_id.as_deref(),
                                    },
                                )
                                .await?;
                            if let Some(c) = exec.changed {
                                turn_changed = Some(turn_changed.unwrap_or(false) || c);
                            }
                            if let Some(r) = exec.changed_ratio {
                                turn_changed_ratio =
                                    Some(turn_changed_ratio.map_or(r, |prev| prev.max(r)));
                            }
                            if let Some(pf) = exec.post_frame {
                                last_post_frame = Some(Arc::new(pf));
                            }
                            let step = exec.step;
                            if step.executed
                                && crate::safety::is_terminal_window(&SafetyContext {
                                    active_window_title: active_win
                                        .as_ref()
                                        .map(|w| w.title.as_str()),
                                    active_window_app: active_win
                                        .as_ref()
                                        .and_then(|w| w.app_name.as_deref()),
                                    ..SafetyContext::default()
                                })
                            {
                                match &step.action {
                                    Action::TypeText { text, press_enter } => {
                                        run_state.push_typed_in_shell(text, *press_enter);
                                    }
                                    Action::A11ySetValue { text, .. } => {
                                        run_state.push_typed_in_shell(text, false);
                                    }
                                    _ => {}
                                }
                            }
                            let out_preview =
                                crate::safety::sanitize_untrusted_text(&step.output, 100);
                            history.push(format!("{} => {out_preview}", step.description));
                            if history.len() > 20 {
                                history.remove(0);
                            }
                            on_event(&RunEvent::StepCompleted(step.clone()));
                            let step_action = step.action.clone();
                            let step_risk = step.safety.risk;
                            let step_block_kind = step.safety.block_kind;
                            let step_executed = step.executed;
                            if step_executed && matches!(&step_action, Action::Annotate { .. }) {
                                run_state.active_directive = None;
                                guide_replans = 0;
                            }
                            steps.push(step);

                            if exec.changed == Some(true) {
                                repeat_obs_hash = repeat_obs_hash.wrapping_add(1);
                            }
                            let (fw, fh) = frame_dims.unwrap_or((1280, 720));
                            let post_win = self.backend.active_window().await.ok().flatten();
                            let post_struct_hash = compute_structural_hash(
                                last_post_frame.as_deref(),
                                post_win.as_ref(),
                                a11y_count,
                            );
                            let obs_hash = post_struct_hash.unwrap_or(repeat_obs_hash);
                            let window_changed = match (&active_win, &post_win) {
                                (Some(a), Some(b)) => window_identity_changed(a, b),
                                _ => false,
                            };

                            let step_outcome = if exec.failed {
                                StepOutcomeKind::Failed
                            } else if !step_executed {
                                StepOutcomeKind::Denied
                            } else if exec.changed == Some(false) {
                                StepOutcomeKind::NoOp
                            } else {
                                StepOutcomeKind::Succeeded
                            };
                            if exec.failed {
                                skip_settle = false;
                            }
                            let step_dsl = format_action_human(&step_action, exec.target.as_ref());
                            if step_executed && let Some(count) = actions_since_ask.as_mut() {
                                *count += 1;
                                if *count > 0 {
                                    anti_ping_pong_used = false;
                                }
                            }
                            self.emit_trace(TraceEvent::ActionExecuted {
                                turn,
                                step: step_counter,
                                dsl: step_dsl.clone(),
                                outcome: step_outcome,
                                patch_changed: exec.changed,
                                patch_delta: exec.changed_ratio,
                                latency_ms: step_started.elapsed().as_millis() as u64,
                                timestamp_ms: now_timestamp_ms(),
                            });
                            if step_executed {
                                turn_executed_count += 1;
                            }
                            if step_outcome != StepOutcomeKind::Succeeded
                                || !is_semantic_text_action(&step_action)
                            {
                                turn_all_actions_clean = false;
                            }
                            run_state.record_step(JournalEntry {
                                step: steps.len(),
                                turn,
                                action_dsl: step_dsl,
                                target_summary: None,
                                risk: step_risk,
                                structural_hash_before: last_structural_hash,
                                structural_hash_after: post_struct_hash,
                                patch_changed: exec.changed,
                                patch_delta: exec.changed_ratio,
                                window_before: active_win
                                    .as_ref()
                                    .map(|w| crate::safety::sanitize_untrusted_text(&w.title, 120)),
                                window_after: post_win
                                    .as_ref()
                                    .map(|w| crate::safety::sanitize_untrusted_text(&w.title, 120)),
                                latency_ms: step_started.elapsed().as_millis() as u64,
                                outcome: step_outcome,
                            });
                            let pre_step_struct_hash = last_structural_hash;
                            if let Some(pw) = post_win.as_ref() {
                                prev_window_info = Some(pw.clone());
                                active_win = Some(pw.clone());
                            }
                            last_structural_hash = post_struct_hash;
                            last_mutation_at = Some(Instant::now());

                            if step_block_kind == Some(SafetyBlockKind::GuideMutationForbidden) {
                                let blocked_output =
                                    steps.last().map(|s| s.output.as_str()).unwrap_or_default();
                                let action_key = crate::state::normalized_action_key(&step_action);
                                run_state.record_dead_end(
                                    action_key,
                                    pre_step_struct_hash,
                                    blocked_output,
                                );
                                if guide_replans < MAX_GUIDE_REPLANS {
                                    guide_replans += 1;
                                    run_state.active_directive = Some(crate::CoachDirective {
                                        level: crate::RecoveryLevel::L1Nudge,
                                        reason: "guide_mutation_forbidden".into(),
                                        constraint: "Guide mode is read-only. You MUST NOT mutate the desktop. Emit annotate or clear_annotations to show the user where to act, or done/ask_user.".into(),
                                        bump_thinking: false,
                                    });
                                    self.emit_trace(TraceEvent::SupervisorDecision {
                                        turn,
                                        kind: "replan".to_string(),
                                        level: run_state.recovery_level,
                                        reason: format!("guide_mutation_forbidden ({guide_replans}/{MAX_GUIDE_REPLANS})"),
                                        timestamp_ms: now_timestamp_ms(),
                                    });
                                } else {
                                    run_state.phase = RunPhase::Aborted;
                                    self.emit_trace(TraceEvent::SupervisorDecision {
                                        turn,
                                        kind: "abort".to_string(),
                                        level: run_state.recovery_level,
                                        reason: "guide_mutation_replan_limit_reached".to_string(),
                                        timestamp_ms: now_timestamp_ms(),
                                    });
                                    done_summary = Some("Guide mode stopped: planner attempted mutations repeatedly instead of emitting annotations.".into());
                                    finished = true;
                                }
                                break;
                            }

                            if exec.failed {
                                let failed_output =
                                    steps.last().map(|s| s.output.as_str()).unwrap_or_default();
                                let action_key = crate::state::normalized_action_key(&step_action);
                                run_state.record_dead_end(
                                    action_key,
                                    pre_step_struct_hash,
                                    failed_output,
                                );
                                let dir = crate::CoachDirective {
                                    level: crate::RecoveryLevel::L1Nudge,
                                    reason: failed_output.to_string(),
                                    constraint: "Previous action failed with invalid or unsupported input; choose a different valid action.".into(),
                                    bump_thinking: false,
                                };
                                run_state.active_directive = Some(dir);
                                break;
                            }

                            let cand = action_to_candidate(&step_action);
                            let remaining_in_batch = !rx.is_empty();
                            if !skip_settle {
                                match supervisor.evaluate_step(
                                    &mut run_state,
                                    &SupervisorStepInput {
                                        action: &step_action,
                                        action_candidate: cand.as_ref(),
                                        frame_dims: (fw, fh),
                                        obs_hash,
                                        structural_hash: post_struct_hash,
                                        patch_changed: exec.changed,
                                        window_changed,
                                        target_editable: exec.target_editable,
                                        remaining_in_batch,
                                    },
                                ) {
                                    SupervisorOutcome::Continue => {}
                                    SupervisorOutcome::FlushBatch { .. } => {
                                        run_state.phase = RunPhase::Recovering;
                                        self.emit_trace(TraceEvent::SupervisorDecision {
                                            turn,
                                            kind: "flush_batch".to_string(),
                                            level: run_state.recovery_level,
                                            reason: "flushing remaining batch".to_string(),
                                            timestamp_ms: now_timestamp_ms(),
                                        });
                                        self.emit_trace(TraceEvent::PhaseChanged {
                                            turn,
                                            phase: run_state.phase,
                                            recovery_level: run_state.recovery_level,
                                            timestamp_ms: now_timestamp_ms(),
                                        });
                                        break;
                                    }
                                    SupervisorOutcome::Replan(reason) => {
                                        run_state.phase = RunPhase::Recovering;
                                        self.emit_trace(TraceEvent::SupervisorDecision {
                                            turn,
                                            kind: "replan".to_string(),
                                            level: run_state.recovery_level,
                                            reason: reason.reason,
                                            timestamp_ms: now_timestamp_ms(),
                                        });
                                        self.emit_trace(TraceEvent::PhaseChanged {
                                            turn,
                                            phase: run_state.phase,
                                            recovery_level: run_state.recovery_level,
                                            timestamp_ms: now_timestamp_ms(),
                                        });
                                        break;
                                    }
                                    SupervisorOutcome::AskUser {
                                        question,
                                        diagnosis,
                                    } => {
                                        self.emit_trace(TraceEvent::SupervisorDecision {
                                            turn,
                                            kind: "ask_user".to_string(),
                                            level: run_state.recovery_level,
                                            reason: diagnosis.clone(),
                                            timestamp_ms: now_timestamp_ms(),
                                        });
                                        if let Some(handler) = &self.ask_user_handler {
                                            run_state.phase = RunPhase::AwaitingUser;
                                            self.emit_trace(TraceEvent::PhaseChanged {
                                                turn,
                                                phase: run_state.phase,
                                                recovery_level: run_state.recovery_level,
                                                timestamp_ms: now_timestamp_ms(),
                                            });
                                            let req = AskUserRequest {
                                                id: format!("ask-{turn}-{count}"),
                                                question: question.clone(),
                                                diagnosis: Some(diagnosis),
                                                turn,
                                            };
                                            let reply = self
                                                .await_ask_user(
                                                    handler.as_ref(),
                                                    &req,
                                                    turn,
                                                    monitor.as_ref(),
                                                    terminal_cancel_reason,
                                                    &mut on_event,
                                                )
                                                .await;
                                            match reply? {
                                                AskUserReply::Reply { text } => {
                                                    self.emit_trace(TraceEvent::UserDecision {
                                                        timestamp_ms: now_timestamp_ms(),
                                                        turn,
                                                        kind: "ask_user".to_string(),
                                                        decision: "reply".to_string(),
                                                        detail: Some(
                                                            crate::sanitize_untrusted_text(
                                                                &text, 160,
                                                            ),
                                                        ),
                                                    });
                                                    run_state.on_user_clarification(question, text);
                                                    actions_since_ask = Some(0);
                                                    anti_ping_pong_used = false;
                                                    break;
                                                }
                                                AskUserReply::ResumedAfterManualAction => {
                                                    self.emit_trace(TraceEvent::UserDecision {
                                                        timestamp_ms: now_timestamp_ms(),
                                                        turn,
                                                        kind: "ask_user".to_string(),
                                                        decision: "resumed_after_manual_action"
                                                            .to_string(),
                                                        detail: None,
                                                    });
                                                    run_state.on_user_clarification(
                                                        question,
                                                        "User adjusted the screen manually",
                                                    );
                                                    actions_since_ask = Some(0);
                                                    anti_ping_pong_used = false;
                                                    break;
                                                }
                                                AskUserReply::Cancel => {
                                                    self.emit_trace(TraceEvent::UserDecision {
                                                        timestamp_ms: now_timestamp_ms(),
                                                        turn,
                                                        kind: "ask_user".to_string(),
                                                        decision: "cancel".to_string(),
                                                        detail: None,
                                                    });
                                                    run_state.phase = RunPhase::Aborted;
                                                    done_summary = Some("Cancelled by user".into());
                                                    finished = true;
                                                    break;
                                                }
                                            }
                                        } else {
                                            run_state.phase = RunPhase::AwaitingUser;
                                            done_summary = Some(question);
                                            finished = true;
                                            break;
                                        }
                                    }
                                    SupervisorOutcome::Abort { reason } => {
                                        run_state.phase = RunPhase::Aborted;
                                        self.emit_trace(TraceEvent::SupervisorDecision {
                                            turn,
                                            kind: "abort".to_string(),
                                            level: run_state.recovery_level,
                                            reason: reason.clone(),
                                            timestamp_ms: now_timestamp_ms(),
                                        });
                                        self.emit_trace(TraceEvent::PhaseChanged {
                                            turn,
                                            phase: run_state.phase,
                                            recovery_level: run_state.recovery_level,
                                            timestamp_ms: now_timestamp_ms(),
                                        });
                                        done_summary = Some(format!("Stopped: {reason}"));
                                        finished = true;
                                        break;
                                    }
                                }
                            }
                            if step_executed {
                                consecutive_stale_aborts = 0;
                            }
                            if let Some(hub) = self.screen_hub.as_ref() {
                                let st = hub.latest();
                                watch_win_id = st.active_window_id;
                                watch_frame_seq = st.frame_seq;
                                if let Some(hrx) = hub_rx.as_mut() {
                                    hrx.mark_unchanged();
                                }
                                watch_armed = !Self::is_background_window_for(&turn_scope)
                                    && !is_multi_surface
                                    && !matches!(
                                        self.mode,
                                        ExecutionMode::DryRun | ExecutionMode::Guide
                                    )
                                    && consecutive_stale_aborts < 3;
                            }
                        }
                        Ok::<(), GlideError>(())
                    };
                    tokio::pin!(plan_fut);
                    tokio::pin!(exec_fut);
                    let mut plan_done = false;
                    loop {
                        tokio::select! {
                            biased;
                            _ = self.cancel_signal.cancelled() => {
                                let _ = self.backend.release_all_inputs().await;
                                break Err(GlideError::Cancelled);
                            }
                            res = &mut plan_fut, if !plan_done => {
                                if let Err(err) = res {
                                    break Err(err);
                                }
                                plan_done = true;
                            }
                            res = &mut exec_fut => {
                                break res;
                            }
                            Some(Ok(())) = async {
                                match takeover_rx.as_mut() {
                                    Some(rx) => Some(rx.changed().await),
                                    None => std::future::pending().await,
                                }
                            } => {
                                if monitor.as_ref().and_then(|m| m.latest()).is_some() {
                                    takeover.store(true, Ordering::Relaxed);
                                    self.cancel_signal.cancel();
                                    let _ = self.backend.release_all_inputs().await;
                                    break Err(GlideError::Cancelled);
                                }
                            }
                        }
                    }
                };
                if let Err(err) = inner_res {
                    if matches!(err, GlideError::Cancelled) {
                        let _ = self.backend.release_all_inputs().await;
                        if takeover.load(Ordering::Relaxed) {
                            on_event(&RunEvent::Interrupted {
                                reason: "user takeover".into(),
                            });
                        }
                    }
                    return Err(err);
                }
                let latency_ms = started.elapsed().as_millis() as u64;

                if let Some(logger) = &self.trajectory_logger {
                    let _ = logger.append(&TrajectoryRecord {
                        step: turn as u64,
                        goal: trimmed.to_string(),
                        frame_hash,
                        frame_dims,
                        candidates,
                        chosen_id: None,
                        tier: ExecutionTier::Tier2Escalate,
                        escalated: true,
                        changed: turn_changed,
                        changed_ratio: turn_changed_ratio,
                        latency_ms,
                    });
                }

                on_event(&RunEvent::Planned {
                    turn,
                    source: format!("{}:{turn_model}", turn_planner.id()),
                    count,
                });

                if count == 0 && !stale_aborted {
                    break;
                }
            }

            prev_turn_a11y_clean = run_state.recovery_level == RecoveryLevel::L0Healthy
                && turn_executed_count > 0
                && turn_all_actions_clean;

            if finished || self.mode == ExecutionMode::DryRun {
                break;
            }
        }

        if !matches!(run_state.phase, RunPhase::Aborted | RunPhase::AwaitingUser) {
            run_state.phase = RunPhase::Done;
            self.emit_trace(TraceEvent::PhaseChanged {
                turn: turns_completed,
                phase: run_state.phase,
                recovery_level: run_state.recovery_level,
                timestamp_ms: now_timestamp_ms(),
            });
        }
        let step_descriptions: Vec<String> = steps
            .iter()
            .map(|s| crate::session::describe_action_redacted(&s.action))
            .collect();
        let turn_outcome = if run_state.phase == RunPhase::Aborted
            || done_summary.as_deref() == Some("Cancelled by user")
        {
            crate::session::TurnOutcome::Cancelled
        } else {
            crate::session::TurnOutcome::Completed
        };
        self.record_session_turn(
            trimmed,
            done_summary.clone(),
            step_descriptions,
            input_source,
            turn_outcome,
        )
        .await;

        on_event(&RunEvent::Finished {
            turns: turns_completed,
            summary: done_summary.clone(),
        });

        Ok(RunOutcome {
            prompt: trimmed.to_string(),
            source,
            mode: self.mode,
            backend: self.backend.label().to_string(),
            turns: turns_completed,
            done_summary,
            steps,
        })
    }

    async fn record_session_turn(
        &self,
        prompt: &str,
        assistant_reply: Option<String>,
        actions: Vec<String>,
        source: crate::session::InputSource,
        outcome: crate::session::TurnOutcome,
    ) {
        let Some(session) = &self.session else {
            return;
        };
        let active_app = self
            .backend
            .active_window()
            .await
            .ok()
            .flatten()
            .and_then(|w| {
                w.app_name.or_else(|| {
                    let t = w.title.trim();
                    if t.is_empty() {
                        None
                    } else {
                        Some(t.to_string())
                    }
                })
            });
        if let Ok(mut guard) = session.lock() {
            guard.record_turn_with_meta(
                prompt.to_string(),
                assistant_reply,
                actions,
                active_app,
                source,
                outcome,
            );
        }
    }

    fn monitor_bounds_in_coord_space(
        mon: &axp_cu::MonitorInfo,
        coord_space: axp_cu::InputCoordSpace,
    ) -> (i32, i32, i32, i32) {
        match coord_space {
            axp_cu::InputCoordSpace::PhysicalPixels => {
                if mon.geometry.physical_width > 0 && mon.geometry.physical_height > 0 {
                    (
                        mon.geometry.physical_origin_x,
                        mon.geometry.physical_origin_y,
                        mon.geometry.physical_width as i32,
                        mon.geometry.physical_height as i32,
                    )
                } else {
                    let scale = f64::from(mon.geometry.scale_factor.max(0.1));
                    (
                        (f64::from(mon.geometry.origin_x) * scale).round() as i32,
                        (f64::from(mon.geometry.origin_y) * scale).round() as i32,
                        (f64::from(mon.geometry.width_pt) * scale).round() as i32,
                        (f64::from(mon.geometry.height_pt) * scale).round() as i32,
                    )
                }
            }
            axp_cu::InputCoordSpace::LogicalPoints => (
                mon.geometry.origin_x,
                mon.geometry.origin_y,
                mon.geometry.width_pt as i32,
                mon.geometry.height_pt as i32,
            ),
        }
    }

    async fn resolve_active_monitor_id_for(&self, turn_scope: &ExecutionScope) -> Option<String> {
        match turn_scope {
            ExecutionScope::BackgroundWindow { .. }
            | ExecutionScope::Windows { .. }
            | ExecutionScope::AllMonitors
            | ExecutionScope::Monitors { .. } => return None,
            ExecutionScope::Monitor { monitor_id } => return Some(monitor_id.clone()),
            ExecutionScope::FullDesktop => {}
        }
        if self.scope_override.is_none()
            && let Some(id) = self.config.monitor_id.as_ref()
        {
            return Some(id.clone());
        }
        let active_win = self.backend.active_window().await.ok().flatten()?;
        let monitors = self.backend.list_monitors().await.ok()?;
        let bounds = active_win.bounds?;
        let cx = bounds.x + (bounds.width / 2) as i32;
        let cy = bounds.y + (bounds.height / 2) as i32;
        for mon in &monitors {
            let (mx, my, mw, mh) = Self::monitor_bounds_in_coord_space(mon, active_win.coord_space);
            if cx >= mx && cx < mx + mw && cy >= my && cy < my + mh {
                if mon.is_primary {
                    return None;
                }
                return Some(mon.id.clone());
            }
        }
        None
    }

    async fn guarded_capture_raw(
        &self,
        monitor_id: Option<&str>,
    ) -> axp_cu::CuResult<Option<RawFrame>> {
        if let Some(guard) = &self.capture_guard {
            guard.before_observation_capture().await;
        }
        let res = match monitor_id {
            Some(id) => self.backend.capture_monitor_raw(id).await,
            None => self.backend.capture_raw().await,
        };
        if let Some(guard) = &self.capture_guard {
            guard.after_observation_capture().await;
        }
        res
    }

    fn encode_b64_jpeg(raw: &RawFrame, max_dim: u32, quality: u8) -> Option<(String, u32, u32)> {
        let encoded = axp_cu::encode_resized_jpeg(raw, max_dim, quality).ok()?;
        let b64 = base64::engine::general_purpose::STANDARD.encode(&encoded.bytes);
        Some((b64, encoded.width, encoded.height))
    }

    fn is_sensitive_window(win: &axp_cu::WindowInfo) -> bool {
        crate::secure_mask::contains_sensitive_surface_token(&win.title)
            || win
                .app_name
                .as_deref()
                .is_some_and(crate::secure_mask::contains_sensitive_surface_token)
    }

    #[allow(clippy::too_many_arguments)]
    fn rect_intersection(
        ax: i32,
        ay: i32,
        aw: i32,
        ah: i32,
        bx: i32,
        by: i32,
        bw: i32,
        bh: i32,
    ) -> Option<(i32, i32, i32, i32)> {
        let x0 = ax.max(bx);
        let y0 = ay.max(by);
        let x1 = (ax + aw).min(bx + bw);
        let y1 = (ay + ah).min(by + bh);
        if x1 > x0 && y1 > y0 {
            Some((x0, y0, x1 - x0, y1 - y0))
        } else {
            None
        }
    }

    async fn observe_multi_monitors(
        &self,
        turn: usize,
        history: &[String],
        filter_ids: Option<&[String]>,
        last_acted_surface_id: Option<&str>,
    ) -> Option<(
        Observation,
        usize,
        Option<A11ySnapshot>,
        Option<CompactA11ySnapshot>,
        Option<Arc<RawFrame>>,
        Option<FallbackFrame>,
        Option<axp_cu::A11yNode>,
        bool,
        bool,
        Option<WindowInfo>,
        Option<String>,
        (Option<String>, u64),
        Option<CompositeMonitorLayout>,
        Option<MultiSurfaceLayout>,
    )> {
        let all_monitors = self.backend.list_monitors().await.ok()?;
        let mut selected: Vec<axp_cu::MonitorInfo> = if let Some(ids) = filter_ids {
            ids.iter()
                .filter_map(|id| all_monitors.iter().find(|m| &m.id == id).cloned())
                .collect()
        } else {
            all_monitors
        };
        if selected.len() <= 1 {
            return None;
        }
        if self.config.all_displays_mode == crate::config::AllDisplaysMode::StitchedComposite {
            if let Some(guard) = &self.capture_guard {
                guard.before_observation_capture().await;
            }
            let comp_res = if filter_ids.is_some() {
                capture_monitors_subset_composite(&self.backend, &selected, 2560).await
            } else {
                capture_all_monitors_composite(&self.backend, 2560).await
            };
            if let Some(guard) = &self.capture_guard {
                guard.after_observation_capture().await;
            }
            let (comp_frame, layout) = comp_res.ok()?;
            let (
                a11y_json,
                a11y_count,
                raw_a11y_out,
                compact_a11y,
                focused_node,
                focused_probe_ok,
                a11y_tree_ok,
            ) = self.read_foreground_a11y_and_focus(None).await;
            return Some((
                Observation {
                    turn,
                    history: history.to_vec(),
                    a11y_json,
                    ..Observation::default()
                },
                a11y_count,
                raw_a11y_out,
                compact_a11y,
                Some(Arc::new(comp_frame)),
                None,
                focused_node,
                focused_probe_ok,
                a11y_tree_ok,
                None,
                None,
                (None, 0),
                Some(layout),
                None,
            ));
        }

        // Foveated or FullPerMonitor: pick active monitor for index 0.
        let active_win = self.backend.active_window().await.ok().flatten();
        let active_idx = active_win
            .as_ref()
            .and_then(|w| w.bounds.map(|b| (w.coord_space, b)))
            .and_then(|(cs, b)| {
                let cx = b.x + (b.width / 2) as i32;
                let cy = b.y + (b.height / 2) as i32;
                selected.iter().position(|mon| {
                    let (mx, my, mw, mh) = Self::monitor_bounds_in_coord_space(mon, cs);
                    cx >= mx && cx < mx + mw && cy >= my && cy < my + mh
                })
            })
            .or_else(|| {
                last_acted_surface_id.and_then(|id| selected.iter().position(|m| m.id == id))
            })
            .or_else(|| selected.iter().position(|m| m.is_primary))
            .unwrap_or(0);
        let anchor = selected.remove(active_idx);
        selected.sort_by(|a, b| {
            (a.geometry.origin_x, a.geometry.origin_y, a.id.as_str()).cmp(&(
                b.geometry.origin_x,
                b.geometry.origin_y,
                b.id.as_str(),
            ))
        });
        let mut ordered = Vec::with_capacity(1 + selected.len());
        ordered.push(anchor);
        ordered.extend(selected);

        let all_windows = self.backend.list_windows().await.unwrap_or_default();
        let any_remote = crate::secure_mask::is_remote_provider(&self.provider, None)
            || self
                .config
                .fallback_provider
                .as_ref()
                .is_some_and(|s| crate::secure_mask::is_remote_provider(s, None))
            || self.config.system1_provider.as_deref().is_some_and(|p| {
                ProviderSpec::parse(p)
                    .map(|s| crate::secure_mask::is_remote_provider(&s, None))
                    .unwrap_or(true)
            });
        let is_native_os = self.backend.is_native_os();
        let peripheral_max_dim =
            if self.config.all_displays_mode == crate::config::AllDisplaysMode::Foveated {
                1024
            } else {
                1280
            };
        let peripheral_quality =
            if self.config.all_displays_mode == crate::config::AllDisplaysMode::Foveated {
                70
            } else {
                75
            };

        let mut primary_raw: Option<RawFrame> = None;
        let mut extra_frames = Vec::new();
        let mut entries = Vec::with_capacity(ordered.len());
        let mut topo_lines = Vec::with_capacity(ordered.len());
        let mut topo_norm_lines = Vec::with_capacity(ordered.len());
        let anchor_mon = ordered[0].clone();
        let coord_space = active_win
            .as_ref()
            .map(|w| w.coord_space)
            .unwrap_or(axp_cu::InputCoordSpace::LogicalPoints);

        for (i, mon) in ordered.iter().enumerate() {
            let alias = format!("display_{}", i + 1);
            let is_active = i == 0;
            let raw_opt = match self.guarded_capture_raw(Some(&mon.id)).await {
                Ok(Some(raw)) => Some(raw),
                _ => {
                    if let Some(guard) = &self.capture_guard {
                        guard.before_observation_capture().await;
                    }
                    let shot_res = self.backend.capture_monitor(&mon.id).await;
                    if let Some(guard) = &self.capture_guard {
                        guard.after_observation_capture().await;
                    }
                    match shot_res {
                        Ok(shot) if !shot.bytes.is_empty() => decode_screenshot_to_raw_frame(&shot)
                            .ok()
                            .map(|mut decoded| {
                                let g = mon.geometry;
                                decoded.display = Some(
                                    if decoded.width == g.physical_width
                                        && decoded.height == g.physical_height
                                    {
                                        g
                                    } else {
                                        let sx = if g.width_pt > 0 {
                                            f64::from(decoded.width) / f64::from(g.width_pt)
                                        } else {
                                            f64::from(g.scale_factor)
                                        };
                                        let sy = if g.height_pt > 0 {
                                            f64::from(decoded.height) / f64::from(g.height_pt)
                                        } else {
                                            f64::from(g.scale_factor)
                                        };
                                        let scale_x = if g.physical_width > 0 {
                                            f64::from(decoded.width) / f64::from(g.physical_width)
                                        } else {
                                            1.0
                                        };
                                        let scale_y = if g.physical_height > 0 {
                                            f64::from(decoded.height) / f64::from(g.physical_height)
                                        } else {
                                            1.0
                                        };
                                        axp_cu::DisplayGeometry {
                                            origin_x: g.origin_x,
                                            origin_y: g.origin_y,
                                            width_pt: g.width_pt,
                                            height_pt: g.height_pt,
                                            physical_origin_x: (f64::from(g.physical_origin_x)
                                                * scale_x)
                                                .round()
                                                as i32,
                                            physical_origin_y: (f64::from(g.physical_origin_y)
                                                * scale_y)
                                                .round()
                                                as i32,
                                            physical_width: decoded.width,
                                            physical_height: decoded.height,
                                            scale_factor: ((sx + sy) * 0.5) as f32,
                                            input_space: g.input_space,
                                        }
                                    },
                                );
                                decoded
                            }),
                        _ => None,
                    }
                }
            };
            let Some(mut raw) = raw_opt else {
                continue;
            };
            let mut withheld = false;
            if !is_active && any_remote && is_native_os && self.config.privacy.mask_secure_fields {
                let (mx, my, mw, mh) = Self::monitor_bounds_in_coord_space(mon, coord_space);
                let mut mask_rects = Vec::new();
                for w in &all_windows {
                    let Some(b) = w.bounds else {
                        continue;
                    };
                    if let Some((ix, iy, iw, ih)) = Self::rect_intersection(
                        mx,
                        my,
                        mw,
                        mh,
                        b.x,
                        b.y,
                        b.width as i32,
                        b.height as i32,
                    ) && Self::is_sensitive_window(w)
                    {
                        if self.config.privacy.fail_closed_remote_frames {
                            withheld = true;
                            break;
                        }
                        let sx = if mw > 0 {
                            f64::from(raw.width) / f64::from(mw)
                        } else {
                            1.0
                        };
                        let sy = if mh > 0 {
                            f64::from(raw.height) / f64::from(mh)
                        } else {
                            1.0
                        };
                        mask_rects.push(axp_cu::Rect {
                            x: ((ix - mx) as f64 * sx).round().max(0.0) as i32,
                            y: ((iy - my) as f64 * sy).round().max(0.0) as i32,
                            width: (iw as f64 * sx).round().max(1.0) as u32,
                            height: (ih as f64 * sy).round().max(1.0) as u32,
                        });
                    }
                }
                if !withheld && !mask_rects.is_empty() {
                    let count = crate::secure_mask::mask_raw_frame_rects(&mut raw, &mask_rects, 2);
                    if count > 0 {
                        self.emit_trace(TraceEvent::SecureFieldMasked {
                            turn,
                            masked_rects: count,
                            held_frame: false,
                            reason: "peripheral_monitor".into(),
                            timestamp_ms: now_timestamp_ms(),
                        });
                    }
                }
            }
            if withheld {
                continue;
            }
            let rel = if is_active {
                "Primary".to_string()
            } else {
                classify_relative_position(&anchor_mon, mon).to_string()
            };
            let label = format!("{alias} ({}, {rel})", mon.name);
            let (enc_w, enc_h, b64_opt) = if is_active {
                let w = raw.width;
                let h = raw.height;
                let (ew, eh) = if w > 1280 || h > 1280 {
                    let scale = 1280.0 / f64::from(w.max(h));
                    (
                        (f64::from(w) * scale).round().max(1.0) as u32,
                        (f64::from(h) * scale).round().max(1.0) as u32,
                    )
                } else {
                    (w, h)
                };
                (ew, eh, None)
            } else {
                let Some((b64, ew, eh)) =
                    Self::encode_b64_jpeg(&raw, peripheral_max_dim, peripheral_quality)
                else {
                    continue;
                };
                (ew, eh, Some(b64))
            };
            topo_lines.push(format!("- {label}: {enc_w}x{enc_h}"));
            topo_norm_lines.push(format!("- {label}"));
            entries.push(MultiSurfaceEntry {
                alias: alias.clone(),
                os_id: mon.id.clone(),
                kind: SurfaceKind::Monitor(mon.clone()),
                image_width: enc_w,
                image_height: enc_h,
                is_active,
            });
            if is_active {
                primary_raw = Some(raw);
            } else if let Some(b64) = b64_opt {
                extra_frames.push(ObservationFrame {
                    surface_id: alias,
                    label,
                    width: enc_w,
                    height: enc_h,
                    mime: "image/jpeg".to_string(),
                    base64: b64,
                });
            }
        }
        if entries.is_empty() {
            return None;
        }
        let (
            a11y_json,
            a11y_count,
            raw_a11y_out,
            compact_a11y,
            focused_node,
            focused_probe_ok,
            a11y_tree_ok,
        ) = self.read_foreground_a11y_and_focus(None).await;
        let primary_entry = &entries[0];
        let obs = Observation {
            turn,
            screen_width: Some(primary_entry.image_width),
            screen_height: Some(primary_entry.image_height),
            history: history.to_vec(),
            a11y_json,
            primary_surface_id: Some(primary_entry.alias.clone()),
            primary_surface_label: Some(format!(
                "{} ({}, Primary)",
                primary_entry.alias, anchor_mon.name
            )),
            surface_topology: Some(topo_lines.join("\n")),
            surface_topology_normalized: Some(topo_norm_lines.join("\n")),
            extra_frames,
            ..Observation::default()
        };
        let layout = MultiSurfaceLayout {
            entries,
            coord_space,
        };
        Some((
            obs,
            a11y_count,
            raw_a11y_out,
            compact_a11y,
            primary_raw.map(Arc::new),
            None,
            focused_node,
            focused_probe_ok,
            a11y_tree_ok,
            active_win,
            None,
            (None, 0),
            None,
            Some(layout),
        ))
    }

    async fn read_foreground_a11y_and_focus(
        &self,
        pin_bounds: Option<axp_cu::Rect>,
    ) -> (
        Option<String>,
        usize,
        Option<A11ySnapshot>,
        Option<CompactA11ySnapshot>,
        Option<axp_cu::A11yNode>,
        bool,
        bool,
    ) {
        let need_a11y = self.config.observe_a11y || self.config.privacy.mask_secure_fields;
        if !need_a11y {
            return (
                None,
                0,
                None,
                None,
                None,
                false,
                !self.backend.is_native_os(),
            );
        }
        let mut raw_a11y_out =
            match tokio::time::timeout(A11Y_READ_TIMEOUT, self.backend.read_a11y()).await {
                Ok(Ok(snap)) => Some(snap),
                _ => None,
            };
        let a11y_read_ok = raw_a11y_out.is_some();
        let from_a11y = raw_a11y_out
            .as_ref()
            .and_then(|s| s.focused_node().cloned());
        let (focused_node, focused_probe_ok) = if from_a11y.is_some() {
            (from_a11y, true)
        } else {
            match tokio::time::timeout(FOCUSED_NODE_TIMEOUT, self.backend.focused_node()).await {
                Ok(Ok(node)) => (node, true),
                _ => (None, false),
            }
        };
        if let Some(snap) = raw_a11y_out.as_mut()
            && self.config.privacy.mask_secure_fields
        {
            let _ = crate::secure_mask::redact_secure_a11y_snapshot(snap);
        }
        let mut a11y_json = None;
        let mut a11y_count = 0;
        let mut compact_a11y = None;
        if self.config.observe_a11y
            && let Some(raw_a11y) = raw_a11y_out.as_ref()
        {
            let compact = compact_a11y_snapshot(
                raw_a11y,
                A11yFilter {
                    interactive_only: true,
                    drop_empty_labels: true,
                    max_text_len: 120,
                    max_nodes: Some(self.config.max_a11y_nodes),
                },
            );
            a11y_count = compact.nodes.len();
            if a11y_count > 0 {
                let serialized = if let Some(win_bounds) = pin_bounds {
                    let mut rel = compact.clone();
                    for node in &mut rel.nodes {
                        node.bounds[0] -= win_bounds.x;
                        node.bounds[1] -= win_bounds.y;
                    }
                    serde_json::to_string(&rel)
                } else {
                    serde_json::to_string(&compact)
                };
                if let Ok(serialized) = serialized {
                    a11y_json = Some(serialized);
                }
            }
            compact_a11y = Some(compact);
        }
        let a11y_tree_ok = a11y_read_ok || !self.backend.is_native_os();
        (
            a11y_json,
            a11y_count,
            raw_a11y_out,
            compact_a11y,
            focused_node,
            focused_probe_ok,
            a11y_tree_ok,
        )
    }

    async fn observe_multi_windows(
        &self,
        turn: usize,
        history: &[String],
        scoped_windows: &[PinnedWindowTarget],
        last_acted_surface_id: Option<&str>,
    ) -> Option<(
        Observation,
        usize,
        Option<A11ySnapshot>,
        Option<CompactA11ySnapshot>,
        Option<Arc<RawFrame>>,
        Option<FallbackFrame>,
        Option<axp_cu::A11yNode>,
        bool,
        bool,
        Option<WindowInfo>,
        Option<String>,
        (Option<String>, u64),
        Option<CompositeMonitorLayout>,
        Option<MultiSurfaceLayout>,
    )> {
        if scoped_windows.len() < 2 {
            return None;
        }
        let all_windows = self.backend.list_windows().await.unwrap_or_default();
        let all_monitors = self.backend.list_monitors().await.unwrap_or_default();

        // Filter to surviving windows (verifying window_id, pid, and process_start_time_ms).
        let mut surviving = verify_pinned_windows(&self.backend, scoped_windows)
            .await
            .ok()?;
        if surviving.len() < 2 {
            return None;
        }

        // Sort focused or last_acted_surface_id first as window_1.
        let anchor_idx = surviving
            .iter()
            .position(|w| {
                last_acted_surface_id.is_some() && w.window_id.as_deref() == last_acted_surface_id
            })
            .or_else(|| surviving.iter().position(|w| w.focused))
            .unwrap_or(0);
        let anchor_win = surviving.remove(anchor_idx);
        let mut ordered = Vec::with_capacity(1 + surviving.len());
        ordered.push(anchor_win.clone());
        ordered.extend(surviving);

        // Read A11y ONLY for entries[0].
        let need_a11y = self.config.observe_a11y || self.config.privacy.mask_secure_fields;
        let (mut raw_a11y_out, a11y_read_ok) = if need_a11y {
            if let Some(wid) = ordered[0].window_id.as_deref() {
                match tokio::time::timeout(
                    A11Y_READ_TIMEOUT,
                    self.backend.read_a11y_for_window(wid),
                )
                .await
                {
                    Ok(Ok(snap)) => (Some(snap), true),
                    _ => (None, false),
                }
            } else {
                (None, false)
            }
        } else {
            (None, false)
        };
        // Match observe()'s bg_scope branch: never call system-wide focused_node() for a
        // background window target, since A11yNode carries no window_id/pid.
        let focused_node = raw_a11y_out
            .as_ref()
            .and_then(|s| s.focused_node().cloned());
        let focused_probe_ok = raw_a11y_out.is_some();
        if let Some(snap) = raw_a11y_out.as_mut()
            && self.config.privacy.mask_secure_fields
        {
            let _ = crate::secure_mask::redact_secure_a11y_snapshot(snap);
        }
        let mut a11y_json = None;
        let mut a11y_count = 0;
        let mut compact_a11y = None;
        if self.config.observe_a11y
            && let Some(raw_a11y) = raw_a11y_out.as_ref()
        {
            let compact = compact_a11y_snapshot(
                raw_a11y,
                A11yFilter {
                    interactive_only: true,
                    drop_empty_labels: true,
                    max_text_len: 120,
                    max_nodes: Some(self.config.max_a11y_nodes),
                },
            );
            a11y_count = compact.nodes.len();
            if a11y_count > 0 {
                let serialized = if let Some(win_bounds) = anchor_win.bounds {
                    let mut rel = compact.clone();
                    for node in &mut rel.nodes {
                        node.bounds[0] -= win_bounds.x;
                        node.bounds[1] -= win_bounds.y;
                    }
                    serde_json::to_string(&rel)
                } else {
                    serde_json::to_string(&compact)
                };
                if let Ok(serialized) = serialized {
                    a11y_json = Some(serialized);
                }
            }
            compact_a11y = Some(compact);
        }
        let a11y_tree_ok = a11y_read_ok || !self.backend.is_native_os();

        let anchor_mon = anchor_win
            .bounds
            .and_then(|b| {
                let cx = b.x + (b.width / 2) as i32;
                let cy = b.y + (b.height / 2) as i32;
                all_monitors.iter().find(|mon| {
                    let (mx, my, mw, mh) =
                        Self::monitor_bounds_in_coord_space(mon, anchor_win.coord_space);
                    cx >= mx && cx < mx + mw && cy >= my && cy < my + mh
                })
            })
            .or_else(|| all_monitors.iter().find(|m| m.is_primary))
            .or_else(|| all_monitors.first());

        let any_remote = crate::secure_mask::is_remote_provider(&self.provider, None)
            || self
                .config
                .fallback_provider
                .as_ref()
                .is_some_and(|s| crate::secure_mask::is_remote_provider(s, None))
            || self.config.system1_provider.as_deref().is_some_and(|p| {
                ProviderSpec::parse(p)
                    .map(|s| crate::secure_mask::is_remote_provider(&s, None))
                    .unwrap_or(true)
            });
        let is_native_os = self.backend.is_native_os();

        let mut primary_raw: Option<RawFrame> = None;
        let mut extra_frames = Vec::new();
        let mut entries = Vec::with_capacity(ordered.len());
        let mut topo_lines = Vec::with_capacity(ordered.len());
        let mut topo_norm_lines = Vec::with_capacity(ordered.len());

        for (i, win) in ordered.iter().enumerate() {
            let alias = format!("window_{}", i + 1);
            let is_active = i == 0;
            let os_id = win.window_id.clone().unwrap_or_else(|| alias.clone());

            let (raw_opt, used_fallback_crop) = if let Some(wid) = win.window_id.as_deref() {
                if let Some(guard) = &self.capture_guard {
                    guard.before_observation_capture().await;
                }
                let raw_res = self.backend.capture_window_raw(wid).await;
                if let Some(guard) = &self.capture_guard {
                    guard.after_observation_capture().await;
                }
                match raw_res {
                    Ok(Some(raw)) => (Some(raw), false),
                    _ => {
                        if let Some(guard) = &self.capture_guard {
                            guard.before_observation_capture().await;
                        }
                        let shot_res = self.backend.capture_window(wid).await;
                        if let Some(guard) = &self.capture_guard {
                            guard.after_observation_capture().await;
                        }
                        match shot_res {
                            Ok(shot) if !shot.bytes.is_empty() => {
                                (decode_screenshot_to_raw_frame(&shot).ok(), true)
                            }
                            _ => (None, true),
                        }
                    }
                }
            } else {
                (None, false)
            };
            let Some(mut raw) = raw_opt else {
                continue;
            };

            let mut withheld = false;
            if any_remote && is_native_os && self.config.privacy.mask_secure_fields {
                if Self::is_sensitive_window(win) {
                    if self.config.privacy.fail_closed_remote_frames {
                        withheld = true;
                    } else {
                        let full = axp_cu::Rect {
                            x: 0,
                            y: 0,
                            width: raw.width,
                            height: raw.height,
                        };
                        let count = crate::secure_mask::mask_raw_frame_rects(&mut raw, &[full], 0);
                        if count > 0 {
                            self.emit_trace(TraceEvent::SecureFieldMasked {
                                turn,
                                masked_rects: count,
                                held_frame: false,
                                reason: "sensitive_window".into(),
                                timestamp_ms: now_timestamp_ms(),
                            });
                        }
                    }
                } else if used_fallback_crop && let Some(wb) = win.bounds {
                    let mut mask_rects = Vec::new();
                    for other in &all_windows {
                        if other.window_id == win.window_id || !Self::is_sensitive_window(other) {
                            continue;
                        }
                        let Some(ob) = other.bounds else {
                            continue;
                        };
                        if let Some((ix, iy, iw, ih)) = Self::rect_intersection(
                            wb.x,
                            wb.y,
                            wb.width as i32,
                            wb.height as i32,
                            ob.x,
                            ob.y,
                            ob.width as i32,
                            ob.height as i32,
                        ) {
                            if self.config.privacy.fail_closed_remote_frames {
                                withheld = true;
                                break;
                            }
                            let sx = if wb.width > 0 {
                                f64::from(raw.width) / f64::from(wb.width)
                            } else {
                                1.0
                            };
                            let sy = if wb.height > 0 {
                                f64::from(raw.height) / f64::from(wb.height)
                            } else {
                                1.0
                            };
                            mask_rects.push(axp_cu::Rect {
                                x: ((ix - wb.x) as f64 * sx).round().max(0.0) as i32,
                                y: ((iy - wb.y) as f64 * sy).round().max(0.0) as i32,
                                width: (iw as f64 * sx).round().max(1.0) as u32,
                                height: (ih as f64 * sy).round().max(1.0) as u32,
                            });
                        }
                    }
                    if !withheld && !mask_rects.is_empty() {
                        let count =
                            crate::secure_mask::mask_raw_frame_rects(&mut raw, &mask_rects, 2);
                        if count > 0 {
                            self.emit_trace(TraceEvent::SecureFieldMasked {
                                turn,
                                masked_rects: count,
                                held_frame: false,
                                reason: "overlapping_sensitive_window".into(),
                                timestamp_ms: now_timestamp_ms(),
                            });
                        }
                    }
                }
            }
            if withheld {
                continue;
            }

            let Some((b64, enc_w, enc_h)) = Self::encode_b64_jpeg(&raw, 1280, 75) else {
                continue;
            };
            let mon_label = win.bounds.and_then(|b| {
                let cx = b.x + (b.width / 2) as i32;
                let cy = b.y + (b.height / 2) as i32;
                let mon = all_monitors.iter().find(|mon| {
                    let (mx, my, mw, mh) =
                        Self::monitor_bounds_in_coord_space(mon, win.coord_space);
                    cx >= mx && cx < mx + mw && cy >= my && cy < my + mh
                })?;
                let rel = match anchor_mon {
                    Some(am) if am.id == mon.id => "Primary",
                    Some(am) => classify_relative_position(am, mon),
                    None => "Primary",
                };
                Some(format!("{}, {rel}", mon.name))
            });
            let title_label = if win.title.is_empty() {
                os_id.clone()
            } else {
                win.title.clone()
            };
            let label = match &mon_label {
                Some(ml) => format!("{alias} ({title_label}, {ml})"),
                None => format!("{alias} ({title_label})"),
            };
            topo_lines.push(format!("- {label}: {enc_w}x{enc_h}"));
            topo_norm_lines.push(format!("- {label}"));
            entries.push(MultiSurfaceEntry {
                alias: alias.clone(),
                os_id,
                kind: SurfaceKind::Window {
                    window: win.clone(),
                    frame_display: raw.display,
                    monitor_label: mon_label,
                },
                image_width: enc_w,
                image_height: enc_h,
                is_active,
            });
            if is_active {
                primary_raw = Some(raw);
            } else {
                extra_frames.push(ObservationFrame {
                    surface_id: alias,
                    label,
                    width: enc_w,
                    height: enc_h,
                    mime: "image/jpeg".to_string(),
                    base64: b64,
                });
            }
        }
        if entries.is_empty() {
            return None;
        }
        let primary_entry = &entries[0];
        let primary_label = format!(
            "{} ({}, Primary)",
            primary_entry.alias,
            if anchor_win.title.is_empty() {
                primary_entry.os_id.as_str()
            } else {
                anchor_win.title.as_str()
            }
        );
        let obs = Observation {
            turn,
            screen_width: Some(primary_entry.image_width),
            screen_height: Some(primary_entry.image_height),
            history: history.to_vec(),
            a11y_json,
            primary_surface_id: Some(primary_entry.alias.clone()),
            primary_surface_label: Some(primary_label),
            surface_topology: Some(topo_lines.join("\n")),
            surface_topology_normalized: Some(topo_norm_lines.join("\n")),
            extra_frames,
            ..Observation::default()
        };
        let layout = MultiSurfaceLayout {
            entries,
            coord_space: anchor_win.coord_space,
        };
        Some((
            obs,
            a11y_count,
            raw_a11y_out,
            compact_a11y,
            primary_raw.map(Arc::new),
            None,
            focused_node,
            focused_probe_ok,
            a11y_tree_ok,
            Some(anchor_win),
            None,
            (None, 0),
            None,
            Some(layout),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    async fn observe(
        &self,
        turn: usize,
        history: &[String],
        _prev_frame_hash: Option<u64>,
        min_frame_at: Option<Instant>,
        pinned_win: Option<WindowInfo>,
        _last_acted_surface_id: Option<&str>,
        turn_scope: &ExecutionScope,
    ) -> (
        Observation,
        usize,
        Option<A11ySnapshot>,
        Option<CompactA11ySnapshot>,
        Option<Arc<RawFrame>>,
        Option<FallbackFrame>,
        Option<axp_cu::A11yNode>,
        bool,
        bool,
        Option<WindowInfo>,
        Option<String>,
        (Option<String>, u64),
        Option<CompositeMonitorLayout>,
        Option<MultiSurfaceLayout>,
        Option<axp_cu::MonitorInfo>,
    ) {
        let mut a11y_json = None;
        let mut a11y_count = 0;
        let mut raw_a11y_out = None;
        let mut compact_a11y = None;
        let mut a11y_read_ok = false;
        match turn_scope {
            ExecutionScope::AllMonitors => {
                if let Some((o, c, ra, ca, rf, ff, fn_, fpo, ato, aw, rmid, ow, cl, msl)) = self
                    .observe_multi_monitors(turn, history, None, _last_acted_surface_id)
                    .await
                {
                    return (
                        o, c, ra, ca, rf, ff, fn_, fpo, ato, aw, rmid, ow, cl, msl, None,
                    );
                }
            }
            ExecutionScope::Monitors { monitor_ids } => {
                if let Some((o, c, ra, ca, rf, ff, fn_, fpo, ato, aw, rmid, ow, cl, msl)) = self
                    .observe_multi_monitors(
                        turn,
                        history,
                        Some(monitor_ids.as_slice()),
                        _last_acted_surface_id,
                    )
                    .await
                {
                    return (
                        o, c, ra, ca, rf, ff, fn_, fpo, ato, aw, rmid, ow, cl, msl, None,
                    );
                }
            }
            ExecutionScope::Windows { windows, .. } => {
                if let Some((o, c, ra, ca, rf, ff, fn_, fpo, ato, aw, rmid, ow, cl, msl)) = self
                    .observe_multi_windows(turn, history, windows, _last_acted_surface_id)
                    .await
                {
                    return (
                        o, c, ra, ca, rf, ff, fn_, fpo, ato, aw, rmid, ow, cl, msl, None,
                    );
                }
            }
            _ => {}
        }
        let need_a11y = self.config.observe_a11y || self.config.privacy.mask_secure_fields;
        let bg_scope = Self::background_scope_for(turn_scope);
        let all_monitors_scope = matches!(turn_scope, ExecutionScope::AllMonitors);
        let resolved_monitor_id = self.resolve_active_monitor_id_for(turn_scope).await;
        let monitor_id = resolved_monitor_id.as_deref();
        let mut composite_layout: Option<CompositeMonitorLayout> = None;
        let multi_surface_layout: Option<MultiSurfaceLayout> = None;
        let mut used_warm_a11y = false;
        let try_warm_a11y = || -> Option<axp_cu::A11ySnapshot> {
            if bg_scope.is_some() || all_monitors_scope || monitor_id.is_some() || turn != 1 {
                return None;
            }
            let hub = self.screen_hub.as_ref()?;
            let warm = hub.latest();
            if !warm.raw_capture_supported || warm.frame_seq == 0 {
                return None;
            }
            let snap =
                hub.latest_a11y_fresh(2500, warm.frame_seq, warm.active_window_id.as_deref())?;
            let age_ms = snap.captured_at.elapsed().as_millis() as u64;
            self.emit_trace(TraceEvent::SpeculativePrefetchHit {
                timestamp_ms: now_timestamp_ms(),
                age_ms,
            });
            Some(snap.raw_a11y)
        };
        let bypass_warm = self
            .capture_guard
            .as_ref()
            .is_some_and(|g| g.should_bypass_warm_cache());
        let (raw_a11y_res, prefetched_raw) = if all_monitors_scope {
            let a11y_res = if need_a11y {
                tokio::time::timeout(A11Y_READ_TIMEOUT, self.backend.read_a11y())
                    .await
                    .ok()
            } else {
                None
            };
            (a11y_res, None)
        } else if let Some((wid, _pid, _, _)) = bg_scope {
            if need_a11y && self.config.observe_screen && !(self.config.a11y_first && turn == 1) {
                let (a11y_res, raw_res) = tokio::join!(
                    tokio::time::timeout(A11Y_READ_TIMEOUT, self.backend.read_a11y_for_window(wid)),
                    async {
                        if let Some(guard) = &self.capture_guard {
                            guard.before_observation_capture().await;
                        }
                        let res = self
                            .backend
                            .capture_window_raw(wid)
                            .await
                            .map(|o| o.map(Arc::new));
                        if let Some(guard) = &self.capture_guard {
                            guard.after_observation_capture().await;
                        }
                        res
                    }
                );
                (a11y_res.ok(), Some(raw_res))
            } else {
                let a11y_res = if need_a11y {
                    tokio::time::timeout(A11Y_READ_TIMEOUT, self.backend.read_a11y_for_window(wid))
                        .await
                        .ok()
                } else {
                    None
                };
                (a11y_res, None)
            }
        } else if need_a11y && self.config.observe_screen && !(self.config.a11y_first && turn == 1)
        {
            let (a11y_res, raw_res) = match monitor_id {
                Some(id) => {
                    let (a_res, r_res) = tokio::join!(
                        tokio::time::timeout(A11Y_READ_TIMEOUT, self.backend.read_a11y()),
                        self.guarded_capture_raw(Some(id))
                    );
                    (a_res.ok(), r_res.map(|o| o.map(Arc::new)))
                }
                None => {
                    let warm_raw = if bypass_warm {
                        None
                    } else {
                        self.screen_hub
                            .as_ref()
                            .and_then(|hub| match min_frame_at {
                                Some(t) => hub.latest_since(t),
                                None => hub.latest_fresh(500),
                            })
                            .and_then(|state| state.frame)
                            .map(|f| Arc::clone(&f.frame))
                    };
                    if let Some(raw) = warm_raw {
                        let a11y_res = if let Some(cached) = try_warm_a11y() {
                            used_warm_a11y = true;
                            Some(Ok(cached))
                        } else {
                            tokio::time::timeout(A11Y_READ_TIMEOUT, self.backend.read_a11y())
                                .await
                                .ok()
                        };
                        (a11y_res, Ok(Some(raw)))
                    } else if let Some(cached) = try_warm_a11y() {
                        used_warm_a11y = true;
                        (
                            Some(Ok(cached)),
                            self.guarded_capture_raw(None)
                                .await
                                .map(|o| o.map(Arc::new)),
                        )
                    } else {
                        let (a_res, r_res) = tokio::join!(
                            tokio::time::timeout(A11Y_READ_TIMEOUT, self.backend.read_a11y()),
                            self.guarded_capture_raw(None)
                        );
                        (a_res.ok(), r_res.map(|o| o.map(Arc::new)))
                    }
                }
            };
            (a11y_res, Some(raw_res))
        } else {
            let a11y_res = if need_a11y {
                if let Some(cached) = try_warm_a11y() {
                    used_warm_a11y = true;
                    Some(Ok(cached))
                } else {
                    tokio::time::timeout(A11Y_READ_TIMEOUT, self.backend.read_a11y())
                        .await
                        .ok()
                }
            } else {
                None
            };
            (a11y_res, None)
        };
        let (focused_node, focused_probe_ok, active_win) = if bg_scope.is_some() {
            let raw_ok = raw_a11y_res.as_ref().and_then(|r| r.as_ref().ok());
            let from_a11y = raw_ok.and_then(|s| s.focused_node().cloned());
            (from_a11y, raw_ok.is_some(), pinned_win.clone())
        } else if self.config.privacy.mask_secure_fields {
            let raw_ok = raw_a11y_res.as_ref().and_then(|r| r.as_ref().ok());
            let from_a11y = raw_ok.and_then(|s| s.focused_node().cloned());
            // Privacy guard: on warm A11y cache hit, always query focused_node() so a newly
            // focused password field triggers fail-closed masking.
            let need_focused_rpc = used_warm_a11y
                || (from_a11y.is_none() && (!cfg!(target_os = "linux") || raw_ok.is_none()));
            if need_focused_rpc {
                let (f_res, w_res) = tokio::join!(
                    tokio::time::timeout(FOCUSED_NODE_TIMEOUT, self.backend.focused_node()),
                    self.backend.active_window()
                );
                let ok = matches!(f_res, Ok(Ok(_)));
                let node = f_res.ok().and_then(Result::ok).flatten();
                (node, ok, w_res.ok().flatten())
            } else {
                let w_res = self.backend.active_window().await;
                (from_a11y, raw_ok.is_some(), w_res.ok().flatten())
            }
        } else {
            (None, false, None)
        };
        if let Some(Ok(mut raw_a11y)) = raw_a11y_res {
            a11y_read_ok = true;
            if self.config.privacy.mask_secure_fields {
                let _ = crate::secure_mask::redact_secure_a11y_snapshot(&mut raw_a11y);
            }
            if self.config.observe_a11y {
                let compact = compact_a11y_snapshot(
                    &raw_a11y,
                    A11yFilter {
                        interactive_only: true,
                        drop_empty_labels: true,
                        max_text_len: 120,
                        max_nodes: Some(self.config.max_a11y_nodes),
                    },
                );
                a11y_count = compact.nodes.len();
                if a11y_count > 0 {
                    let serialized =
                        if let Some(win_bounds) = pinned_win.as_ref().and_then(|w| w.bounds) {
                            let mut rel = compact.clone();
                            for node in &mut rel.nodes {
                                node.bounds[0] -= win_bounds.x;
                                node.bounds[1] -= win_bounds.y;
                            }
                            serde_json::to_string(&rel)
                        } else {
                            serde_json::to_string(&compact)
                        };
                    if let Ok(serialized) = serialized {
                        a11y_json = Some(serialized);
                    }
                }
                compact_a11y = Some(compact);
            }
            raw_a11y_out = Some(raw_a11y);
        }
        let a11y_tree_ok = a11y_read_ok || !self.backend.is_native_os();

        let skip_vision = self.config.a11y_first && turn == 1 && a11y_count > 0;
        let mut raw_frame: Option<Arc<RawFrame>> = None;
        let mut fallback_frame: Option<FallbackFrame> = None;
        let mut observed_watch: (Option<String>, u64) = (None, 0);
        if self.config.observe_screen && !skip_vision {
            if all_monitors_scope {
                if let Some(guard) = &self.capture_guard {
                    guard.before_observation_capture().await;
                }
                let comp_res = capture_all_monitors_composite(&self.backend, 2560).await;
                if let Some(guard) = &self.capture_guard {
                    guard.after_observation_capture().await;
                }
                if let Ok((comp_frame, layout)) = comp_res {
                    raw_frame = Some(Arc::new(comp_frame));
                    composite_layout = Some(layout);
                }
            } else {
                let raw_res = match prefetched_raw {
                    Some(res) => res,
                    None => self
                        .guarded_capture_raw(monitor_id)
                        .await
                        .map(|o| o.map(Arc::new)),
                };
                if let Ok(Some(raw)) = raw_res {
                    observed_watch = self
                        .screen_hub
                        .as_ref()
                        .map(|h| {
                            let st = h.latest();
                            (st.active_window_id, st.frame_seq)
                        })
                        .unwrap_or((None, 0));
                    raw_frame = Some(raw);
                } else {
                    if let Some(guard) = &self.capture_guard {
                        guard.before_observation_capture().await;
                    }
                    if monitor_id.is_none()
                        && let Ok(encoded) =
                            axp_cu::capture_jpeg(self.backend.as_ref(), 1280, 75).await
                        && !encoded.bytes.is_empty()
                    {
                        fallback_frame = Some(FallbackFrame {
                            bytes: encoded.bytes,
                            mime_type: encoded.mime_type,
                            width: Some(encoded.source_width),
                            height: Some(encoded.source_height),
                        });
                    } else if let Ok(shot) = match monitor_id {
                        Some(id) => self.backend.capture_monitor(id).await,
                        None => self.backend.capture_screen().await,
                    } && !shot.bytes.is_empty()
                    {
                        let (w, h) = match (shot.width, shot.height) {
                            (Some(w), Some(h)) => (Some(w), Some(h)),
                            _ => match image_dimensions(&shot.bytes) {
                                Some((w, h)) => (Some(w), Some(h)),
                                None => (None, None),
                            },
                        };
                        fallback_frame = Some(FallbackFrame {
                            bytes: shot.bytes,
                            mime_type: shot.mime_type,
                            width: w,
                            height: h,
                        });
                    }
                    if let Some(guard) = &self.capture_guard {
                        guard.after_observation_capture().await;
                    }
                }
            }
        }

        let single_monitor = if bg_scope.is_none()
            && !all_monitors_scope
            && composite_layout.is_none()
            && multi_surface_layout.is_none()
        {
            self.backend.list_monitors().await.ok().and_then(|mons| {
                if let Some(mid) = &resolved_monitor_id {
                    mons.into_iter().find(|m| m.id == *mid)
                } else {
                    mons.iter()
                        .find(|m| m.is_primary)
                        .cloned()
                        .or_else(|| mons.into_iter().next())
                }
            })
        } else {
            None
        };
        (
            Observation {
                turn,
                a11y_json,
                history: history.to_vec(),
                ..Observation::default()
            },
            a11y_count,
            raw_a11y_out,
            compact_a11y,
            raw_frame,
            fallback_frame,
            focused_node,
            focused_probe_ok,
            a11y_tree_ok,
            active_win,
            resolved_monitor_id,
            observed_watch,
            composite_layout,
            multi_surface_layout,
            single_monitor,
        )
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_step(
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
    async fn run_step_with_preconditions(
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
                    changed: None,
                    changed_ratio: None,
                    post_frame: None,
                    target_editable: None,
                    target: res.target,
                    failed: false,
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
                    changed: None,
                    changed_ratio: None,
                    post_frame: None,
                    target_editable: None,
                    target: res.target,
                    failed: false,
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
                    changed: *changed,
                    changed_ratio: *changed_ratio,
                    post_frame: res.post_frame,
                    target_editable: res.target_editable,
                    target: res.target,
                    failed: false,
                },
                res.outcome,
            )),
            ActionOutcome::Failed { .. }
            | ActionOutcome::UnknownEffect { .. }
            | ActionOutcome::PreconditionChanged { .. } => Ok((
                StepExec {
                    step: res.step_report,
                    changed: Some(false),
                    changed_ratio: None,
                    post_frame: None,
                    target_editable: None,
                    target: res.target,
                    failed: true,
                },
                res.outcome,
            )),
        }
    }

    async fn ensure_non_gliderun_focus(&self, prompt_lower: &str) -> GlideResult<()> {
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

/// Scales frame-settle timeout according to the configured [`ActionSpeed`].
#[must_use]
pub fn settle_timeout_ms(speed: ActionSpeed, base_ms: u64) -> u64 {
    match speed {
        ActionSpeed::Deliberate => base_ms.saturating_mul(3) / 2,
        ActionSpeed::Balanced => base_ms,
        ActionSpeed::Fast => (base_ms / 2).max(50),
    }
}

/// Resolves the drag duration for [`Action::Drag`], mapping the default `250ms`
/// according to [`ActionSpeed`] while preserving explicit caller durations.
#[must_use]
pub fn effective_drag_duration_ms(speed: ActionSpeed, requested_ms: u32) -> u32 {
    if requested_ms == 250 {
        match speed {
            ActionSpeed::Deliberate => 350,
            ActionSpeed::Balanced => 200,
            ActionSpeed::Fast => 90,
        }
    } else {
        requested_ms.clamp(50, 3000)
    }
}

fn has_ocr_det_model(dir: &std::path::Path) -> bool {
    dir.is_dir()
        && (dir.join("tiny/det.onnx").is_file()
            || dir.join("small/det.onnx").is_file()
            || dir.join("det.onnx").is_file())
}

pub fn default_ocr_models_dir() -> Option<std::path::PathBuf> {
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    for var in ["AXP_CU_OCR_MODELS_DIR", "GLIDERUN_OCR_MODELS_DIR"] {
        if let Ok(val) = std::env::var(var) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                candidates.push(std::path::PathBuf::from(trimmed));
            }
        }
    }
    #[cfg(windows)]
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let trimmed = local_app_data.trim();
        if !trimmed.is_empty() {
            candidates.push(
                std::path::PathBuf::from(trimmed)
                    .join("gliderun")
                    .join("ocr"),
            );
        }
    }
    #[cfg(windows)]
    let home_var = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE"));
    #[cfg(not(windows))]
    let home_var = std::env::var("HOME");
    if let Ok(home) = home_var {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            let home_path = std::path::PathBuf::from(trimmed);
            #[cfg(not(windows))]
            candidates.push(home_path.join(".local/share/gliderun/ocr"));
            candidates.push(home_path.join(".cache/qppocr"));
            candidates.push(home_path.join(".local/share/axp-cu/ocr"));
        }
    }
    candidates.into_iter().find(|p| has_ocr_det_model(p))
}

/// Loads the default local [`OcrEngine`] from environment/standard model directories.
pub fn load_default_ocr_engine() -> Option<Arc<dyn OcrEngine>> {
    default_ocr_engine_from_env()
}

fn default_ocr_engine_from_env() -> Option<Arc<dyn OcrEngine>> {
    let path = default_ocr_models_dir()?;
    let tier = if !path.join("tiny/det.onnx").is_file() && path.join("small/det.onnx").is_file() {
        QppOcrTier::Small
    } else {
        QppOcrTier::Tiny
    };
    let cfg = QppOcrConfig {
        models_dir: path,
        tier,
        ..QppOcrConfig::default()
    };
    QppOcrEngine::new(cfg)
        .ok()
        .map(|e| Arc::new(e) as Arc<dyn OcrEngine>)
}

fn fnv1a_hash(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn image_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    // PNG: 8-byte signature + 4-byte length + "IHDR" + 4-byte width + 4-byte height.
    if bytes.len() >= 24 && bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        return Some((w, h));
    }
    // JPEG: scan SOF0..SOF3 markers (0xFFC0..=0xFFC3).
    if bytes.len() >= 4 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        let mut i = 2;
        while i + 9 < bytes.len() {
            if bytes[i] != 0xFF {
                i += 1;
                continue;
            }
            let marker = bytes[i + 1];
            let seg_len = u16::from_be_bytes([bytes[i + 2], bytes[i + 3]]) as usize;
            if matches!(marker, 0xC0..=0xC3) {
                let h = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]) as u32;
                let w = u16::from_be_bytes([bytes[i + 7], bytes[i + 8]]) as u32;
                return Some((w, h));
            }
            if seg_len < 2 {
                break;
            }
            i += 2 + seg_len;
        }
    }
    None
}

pub(crate) fn action_to_candidate(action: &Action) -> Option<ActionCandidate> {
    let candidate_action = match action {
        Action::Click { x, y, .. } => CandidateAction::Click {
            x: *x as f32,
            y: *y as f32,
        },
        Action::TypeText { text, .. } => CandidateAction::Type {
            x: 0.0,
            y: 0.0,
            text: Some(text.clone()),
        },
        Action::Hotkey { keys } => CandidateAction::Hotkey { keys: keys.clone() },
        Action::Scroll { x, y, clicks, .. } => CandidateAction::Scroll {
            x: *x as f32,
            y: *y as f32,
            dx: 0,
            dy: *clicks,
        },
        Action::Drag {
            from_x,
            from_y,
            to_x,
            to_y,
            ..
        } => CandidateAction::Drag {
            from_x: *from_x as f32,
            from_y: *from_y as f32,
            to_x: *to_x as f32,
            to_y: *to_y as f32,
        },
        Action::OpenTarget { target } => CandidateAction::Semantic {
            capability: format!("open:{target}"),
            params: serde_json::Value::Null,
        },
        Action::A11yInvoke { node_id } => CandidateAction::Semantic {
            capability: format!("a11y_invoke:{node_id}"),
            params: serde_json::Value::Null,
        },
        Action::A11ySetValue { node_id, text } => CandidateAction::Semantic {
            capability: format!("a11y_set_value:{node_id}"),
            params: serde_json::Value::String(text.clone()),
        },
        _ => return None,
    };
    Some(ActionCandidate {
        id: String::new(),
        action: candidate_action,
        source: CandidateSource::A11y,
        role: None,
        label: None,
        bbox: None,
        prior_confidence: 1.0,
    })
}

pub(crate) fn is_copy_or_cut_hotkey(keys: &[String]) -> bool {
    let has_mod = keys.iter().any(|k| {
        let l = k.to_ascii_lowercase();
        matches!(
            l.as_str(),
            "mod" | "ctrl" | "control" | "cmd" | "command" | "super" | "meta"
        )
    });
    let has_cx = keys.iter().any(|k| {
        let l = k.to_ascii_lowercase();
        l == "c" || l == "x"
    });
    has_mod && has_cx
}

fn is_mutating_action(action: &Action) -> bool {
    !matches!(
        action,
        Action::Annotate { .. }
            | Action::ClearAnnotations
            | Action::Label { .. }
            | Action::Capture
            | Action::AskUser { .. }
            | Action::Done { .. }
    )
}

fn convert_tier1_for_guide(
    mapped: Vec<Action>,
    candidate: &ActionCandidate,
) -> Option<Vec<Action>> {
    let mut converted = Vec::with_capacity(mapped.len());
    for action in mapped {
        match action {
            Action::Click { x, y, .. }
            | Action::Scroll { x, y, .. }
            | Action::Drag {
                from_x: x,
                from_y: y,
                ..
            } => {
                converted.push(Action::Annotate {
                    id: Some(format!("guide-{}", candidate.id)),
                    shape: AnnotationShape::Circle,
                    x,
                    y,
                    width: candidate.bbox.map(|b| b.width.round() as i32),
                    height: candidate.bbox.map(|b| b.height.round() as i32),
                    to_x: None,
                    to_y: None,
                    label: candidate.label.clone(),
                    step_number: None,
                    ttl_ms: Some(8000),
                    surface: None,
                    to_surface: None,
                });
            }
            Action::Annotate { .. }
            | Action::ClearAnnotations
            | Action::Label { .. }
            | Action::Capture
            | Action::AskUser { .. }
            | Action::Done { .. } => converted.push(action),
            Action::A11yInvoke { .. } => {
                let b = candidate.bbox?;
                let x = (b.x + b.width / 2.0).round() as i32;
                let y = (b.y + b.height / 2.0).round() as i32;
                converted.push(Action::Annotate {
                    id: Some(format!("guide-{}", candidate.id)),
                    shape: AnnotationShape::Circle,
                    x,
                    y,
                    width: Some(b.width.round() as i32),
                    height: Some(b.height.round() as i32),
                    to_x: None,
                    to_y: None,
                    label: candidate.label.clone(),
                    step_number: None,
                    ttl_ms: Some(8000),
                    surface: None,
                    to_surface: None,
                });
            }
            Action::TypeText { .. }
            | Action::Hotkey { .. }
            | Action::A11ySetValue { .. }
            | Action::OpenTarget { .. } => return None,
        }
    }
    Some(converted)
}

fn is_semantic_text_action(action: &Action) -> bool {
    matches!(
        action,
        Action::A11yInvoke { .. }
            | Action::A11ySetValue { .. }
            | Action::TypeText { .. }
            | Action::Hotkey { .. }
            | Action::OpenTarget { .. }
    )
}

#[allow(clippy::too_many_arguments)]
fn should_skip_followup_vision(
    progressive_perception: bool,
    turn: usize,
    prev_turn_a11y_clean: bool,
    recovery_level: RecoveryLevel,
    mode: ExecutionMode,
    scope: &ExecutionScope,
    a11y_count: usize,
    a11y_truncated: bool,
    prev_structural_hash: Option<u64>,
    current_structural_hash: Option<u64>,
) -> bool {
    progressive_perception
        && turn > 1
        && prev_turn_a11y_clean
        && recovery_level == RecoveryLevel::L0Healthy
        && mode != ExecutionMode::Guide
        && !matches!(
            scope,
            ExecutionScope::AllMonitors
                | ExecutionScope::Monitors { .. }
                | ExecutionScope::Windows { .. }
        )
        && a11y_count > 0
        && !a11y_truncated
        && matches!(
            (prev_structural_hash, current_structural_hash),
            (Some(prev), Some(curr)) if prev != curr
        )
}

pub(crate) fn action_needs_pre_frame(action: &Action) -> bool {
    match action {
        Action::OpenTarget { .. }
        | Action::Click { .. }
        | Action::Drag { .. }
        | Action::Scroll { .. }
        | Action::TypeText { .. }
        | Action::A11yInvoke { .. }
        | Action::A11ySetValue { .. } => true,
        Action::Hotkey { keys } => !is_copy_or_cut_hotkey(keys),
        _ => false,
    }
}

pub(crate) fn post_action_check_for(
    action: &Action,
    input_space: Option<axp_cu::InputCoordSpace>,
    is_background: bool,
) -> Option<PostActionCheck> {
    let coord_space = match input_space {
        Some(axp_cu::InputCoordSpace::PhysicalPixels) => CoordSpace::Physical,
        _ => CoordSpace::Logical,
    };
    if is_background {
        return match action {
            Action::Click { x, y, .. } => Some(PostActionCheck::PatchChanged {
                x: f64::from(*x),
                y: f64::from(*y),
                coord_space,
                radius_px: 24,
                max_diff_ratio: 0.01,
            }),
            _ => None,
        };
    }
    match action {
        Action::OpenTarget { .. }
        | Action::Hotkey { .. }
        | Action::TypeText { .. }
        | Action::A11yInvoke { .. }
        | Action::A11ySetValue { .. } => Some(PostActionCheck::ActiveWindowChanged),
        Action::Click { x, y, .. } => Some(PostActionCheck::Any(vec![
            PostActionCheck::ActiveWindowChanged,
            PostActionCheck::PatchChanged {
                x: f64::from(*x),
                y: f64::from(*y),
                coord_space,
                radius_px: 24,
                max_diff_ratio: 0.01,
            },
        ])),
        _ => None,
    }
}

struct RunTraceGuard {
    run_id: u64,
    trace_bus: Option<TraceBus>,
    turns_started: Arc<AtomicUsize>,
    finished: bool,
}

impl RunTraceGuard {
    fn new(run_id: u64, trace_bus: Option<TraceBus>) -> Self {
        Self {
            run_id,
            trace_bus,
            turns_started: Arc::new(AtomicUsize::new(0)),
            finished: false,
        }
    }

    fn turns_started(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.turns_started)
    }

    fn finish(
        &mut self,
        outcome: crate::session::TurnOutcome,
        turns: usize,
        reason: Option<String>,
    ) {
        if self.finished {
            return;
        }
        self.finished = true;
        let effective_turns = if turns > 0 {
            turns
        } else {
            self.turns_started.load(Ordering::Relaxed)
        };
        if let Some(bus) = self.trace_bus.as_ref() {
            bus.emit(TraceEvent::RunFinished {
                run_id: self.run_id,
                outcome,
                turns: effective_turns,
                reason,
                timestamp_ms: now_timestamp_ms(),
            });
        }
    }
}

impl Drop for RunTraceGuard {
    fn drop(&mut self) {
        if !self.finished {
            let turns = self.turns_started.load(Ordering::Relaxed);
            self.finish(
                crate::session::TurnOutcome::Cancelled,
                turns,
                Some("aborted".to_string()),
            );
        }
    }
}

fn title_app_suffix(title: &str) -> &str {
    title.rsplit_once(" - ").map_or(title, |(_, suffix)| suffix)
}

fn window_identity_changed(a: &axp_cu::WindowInfo, b: &axp_cu::WindowInfo) -> bool {
    if a.pid.is_some()
        || b.pid.is_some()
        || a.window_id.is_some()
        || b.window_id.is_some()
        || a.app_name.is_some()
        || b.app_name.is_some()
    {
        a.pid != b.pid || a.window_id != b.window_id || a.app_name != b.app_name
    } else {
        a.bounds != b.bounds || title_app_suffix(&a.title) != title_app_suffix(&b.title)
    }
}

/// Returns `true` if `win` belongs to Gliderun itself (floating bar, overlay, or settings).
pub fn is_gliderun_window(win: &axp_cu::WindowInfo) -> bool {
    let app_matches = win
        .app_name
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase()
        .contains("gliderun");
    let title_lower = win.title.trim().to_ascii_lowercase();
    let title_matches = matches!(
        title_lower.as_str(),
        "gliderun" | "gliderun settings" | "gliderun overlay" | "gliderun hud"
    );
    app_matches || title_matches
}

/// Returns `true` if `win` is a protected Gliderun window that should not be focused/captured,
/// while allowing `"gliderun settings"` when the user's prompt explicitly asks for Gliderun settings.
pub fn is_gliderun_protected_window(win: &axp_cu::WindowInfo, prompt_lower: &str) -> bool {
    let title_lower = win.title.trim().to_ascii_lowercase();
    if title_lower == "gliderun settings"
        && prompt_lower.contains("gliderun")
        && (prompt_lower.contains("settings") || prompt_lower.contains("preferences"))
    {
        return false;
    }
    is_gliderun_window(win)
}

pub fn translate_single_monitor_annotate(
    action: Action,
    mon: &axp_cu::MonitorInfo,
    obs_w: u32,
    obs_h: u32,
) -> Action {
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
        to_surface,
    } = action
    else {
        return action;
    };
    let transform = CoordTransform::new(
        Some(mon.geometry),
        (mon.geometry.physical_width, mon.geometry.physical_height),
    );
    let (dx, dy) = transform.obs_to_desktop_input(x, y, obs_w, obs_h);
    let (dw, dh) = match (width, height) {
        (Some(w), Some(h)) => {
            let (nw, nh) = transform.obs_size_to_desktop_input(w, h, obs_w, obs_h);
            (Some(nw), Some(nh))
        }
        other => other,
    };
    let (dto_x, dto_y) = match (to_x, to_y) {
        (Some(tx), Some(ty)) => {
            let (ntx, nty) = transform.obs_to_desktop_input(tx, ty, obs_w, obs_h);
            (Some(ntx), Some(nty))
        }
        other => other,
    };
    let surf = format!("monitor:{}", mon.id);
    let surface = surface.or_else(|| Some(surf.clone()));
    let to_surface = if dto_x.is_some() && dto_y.is_some() {
        to_surface.or(Some(surf))
    } else {
        to_surface
    };
    Action::Annotate {
        id,
        shape,
        x: dx,
        y: dy,
        width: dw,
        height: dh,
        to_x: dto_x,
        to_y: dto_y,
        label,
        step_number,
        ttl_ms,
        surface,
        to_surface,
    }
}

fn crop_raw_frame_dirty_rect(frame: &RawFrame, rect: &axp_cu::DirtyRect) -> Option<RawFrame> {
    if rect.width == 0 || rect.height == 0 || frame.width == 0 || frame.height == 0 {
        return None;
    }
    let x0 = rect.x.min(frame.width);
    let y0 = rect.y.min(frame.height);
    let x1 = rect.x.saturating_add(rect.width).min(frame.width);
    let y1 = rect.y.saturating_add(rect.height).min(frame.height);
    let cw = x1.saturating_sub(x0);
    let ch = y1.saturating_sub(y0);
    if cw == 0 || ch == 0 {
        return None;
    }
    let bpp: usize = match frame.format {
        axp_cu::PixelFormat::Rgba8 | axp_cu::PixelFormat::Bgra8 => 4,
        axp_cu::PixelFormat::Rgb8 => 3,
    };
    let src_stride = (frame.width as usize).saturating_mul(bpp);
    let dst_stride = (cw as usize).saturating_mul(bpp);
    let mut bytes = Vec::with_capacity(dst_stride.saturating_mul(ch as usize));
    for row in y0..y1 {
        let start = (row as usize)
            .saturating_mul(src_stride)
            .saturating_add((x0 as usize).saturating_mul(bpp));
        let end = start.saturating_add(dst_stride);
        if end > frame.bytes.len() {
            return None;
        }
        bytes.extend_from_slice(&frame.bytes[start..end]);
    }
    Some(RawFrame {
        bytes,
        width: cw,
        height: ch,
        format: frame.format,
        display: frame.display,
    })
}

fn shift_ocr_candidate(cand: &mut ActionCandidate, dx: f32, dy: f32) {
    if let Some(bb) = cand.bbox.as_mut() {
        bb.x += dx;
        bb.y += dy;
    }
    if let CandidateAction::Click { x, y } = &mut cand.action {
        *x += dx;
        *y += dy;
    }
}

fn apply_display_origin(
    mut visual: Vec<ActionCandidate>,
    display: Option<&axp_cu::DisplayGeometry>,
) -> Vec<ActionCandidate> {
    let Some(d) = display else {
        return visual;
    };
    let ox = d.physical_origin_x as f32;
    let oy = d.physical_origin_y as f32;
    if ox == 0.0 && oy == 0.0 {
        return visual;
    }
    for cand in &mut visual {
        shift_ocr_candidate(cand, ox, oy);
    }
    visual
}

/// Runs OCR using `cache` keyed by `(frame_hash, window_id)`.
///
/// Entries inside `cache` are stored in frame-local physical pixels so [`axp_cu::DirtyRect`]
/// intersection stays exact on multi-monitor and negative-origin HiDPI displays. Output
/// candidates are offset by `frame.display`'s physical origin, matching
/// [`axp_cu::reactive::candidates_from_ocr`] and [`axp_cu::reactive::extract_and_merge_ocr`].
async fn run_cached_ocr(
    cache: &std::sync::Mutex<crate::perception::OcrResultCache>,
    ocr: &dyn OcrEngine,
    frame: &RawFrame,
    primary_candidates: Vec<ActionCandidate>,
    frame_hash: u64,
    window_id: Option<&str>,
    dirty_rects: &[axp_cu::DirtyRect],
) -> Vec<ActionCandidate> {
    let frame_dims = (frame.width, frame.height);
    let lookup = cache.lock().unwrap_or_else(|e| e.into_inner()).lookup(
        frame_hash,
        window_id,
        frame_dims,
        dirty_rects,
    );
    let local_visual = match lookup {
        crate::perception::OcrCacheLookup::ExactHit(cached_visual) => cached_visual,
        crate::perception::OcrCacheLookup::PartialReuse {
            retained_candidates,
            dirty_rects,
        } => {
            let mut fresh_visual = Vec::new();
            for (ri, rect) in dirty_rects.iter().enumerate() {
                let Some(crop) = crop_raw_frame_dirty_rect(frame, rect) else {
                    continue;
                };
                if let Ok(boxes) = ocr.extract_boxes(&crop).await {
                    for (ci, mut cand) in axp_cu::reactive::candidates_from_ocr(&boxes, None)
                        .into_iter()
                        .enumerate()
                    {
                        cand.id = format!("ocr:d{ri}:{ci}");
                        shift_ocr_candidate(&mut cand, rect.x as f32, rect.y as f32);
                        fresh_visual.push(cand);
                    }
                }
            }
            cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .merge_and_store(
                    frame_hash,
                    window_id.map(str::to_string),
                    frame_dims,
                    retained_candidates,
                    fresh_visual,
                    &dirty_rects,
                )
        }
        crate::perception::OcrCacheLookup::Miss => {
            let Ok(boxes) = ocr.extract_boxes(frame).await else {
                return primary_candidates;
            };
            let visual = axp_cu::reactive::candidates_from_ocr(&boxes, None);
            cache.lock().unwrap_or_else(|e| e.into_inner()).store(
                frame_hash,
                window_id.map(str::to_string),
                frame_dims,
                visual.clone(),
            );
            visual
        }
    };
    let display_visual = apply_display_origin(local_visual, frame.display.as_ref());
    axp_cu::reactive::merge_candidates(primary_candidates, display_visual, 0.5)
}

#[cfg(test)]
mod tests {
    use crate::safety::SemanticJudgeVerdict;
    use axp_cu::reactive::RepeatVerdict;

    #[test]
    fn scene_and_ocr_candidates_render_into_plan_context() {
        use axp_cu::reactive::{BoundingBox, OcrBox, candidates_from_ocr};

        let boxes = vec![OcrBox {
            text: "Start New Game".to_string(),
            bbox: BoundingBox {
                x: 500.0,
                y: 420.0,
                width: 180.0,
                height: 44.0,
            },
            confidence: 0.96,
        }];
        let cands = candidates_from_ocr(&boxes, None);
        let scene = analyze_scene(&SceneInput::default(), cands, &SceneConfig::default());
        let compact = scene.to_compact_lines(8);
        assert!(compact.contains("Start New Game"));

        let ctx = PlanContext {
            prompt: "Click Start New Game".to_string(),
            observation: Observation {
                turn: 1,
                scene_lines: Some(compact),
                modal_detected: true,
                ..Observation::default()
            },
            conversation_history: Vec::new(),
            thinking_override: None,
            input_source: crate::session::InputSource::Typed,
            session_id: None,
            preferred_languages: Vec::new(),
            response_language_policy: crate::config::ResponseLanguagePolicy::default(),
        };
        let rendered = ctx.render_user_text();
        assert!(rendered.contains("Foreground modal detected"));
        assert!(rendered.contains("UI Scene compartments (untrusted screen data):"));
        assert!(rendered.contains("<untrusted_screen_text>"));
        assert!(rendered.contains("Start New Game"));
    }
    use super::*;
    use crate::provider::{Planner, ProviderStatus};
    use crate::voice::{TranscribeResult, VoiceProvider, VoiceStatus};
    use axp_cu::BoxFuture;
    use axp_cu::reactive::{RepeatGuard, RepeatGuardConfig};

    struct StaticVoice;

    impl VoiceProvider for StaticVoice {
        fn id(&self) -> &str {
            "static-voice"
        }

        fn status(&self) -> VoiceStatus {
            VoiceStatus {
                id: "static-voice".into(),
                available: true,
                detail: "test".into(),
                detail_hint: None,
                supports_tts: false,
                supports_stt: true,
            }
        }

        fn transcribe<'a>(
            &'a self,
            _req: &'a TranscribeRequest,
        ) -> BoxFuture<'a, GlideResult<TranscribeResult>> {
            Box::pin(async {
                Ok(TranscribeResult {
                    engine: "static-voice".into(),
                    text: "scroll down".into(),
                    raw: serde_json::json!({}),
                })
            })
        }
    }

    struct TwoTurnPlanner;

    impl Planner for TwoTurnPlanner {
        fn id(&self) -> &str {
            "two-turn"
        }

        fn default_model(&self) -> &str {
            "mock"
        }

        fn status(&self) -> ProviderStatus {
            ProviderStatus {
                id: "two-turn".into(),
                aliases: vec![],
                default_model: "mock".into(),
                available: true,
                source: "test".into(),
                kind: "local".into(),
                detail_hint: None,
            }
        }

        fn plan<'a>(
            &'a self,
            _model: &'a str,
            ctx: &'a PlanContext,
        ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
            let turn = ctx.observation.turn;
            let history_len = ctx.observation.history.len();
            Box::pin(async move {
                if turn == 1 {
                    Ok(vec![Action::Click {
                        x: 100,
                        y: 200,
                        button: "left".into(),
                        double: false,
                        surface: None,
                    }])
                } else {
                    Ok(vec![Action::Done {
                        summary: format!("completed on turn {turn} after {history_len} step(s)"),
                    }])
                }
            })
        }
    }

    #[tokio::test]
    async fn instant_command_runs_without_provider_or_network() {
        let runner = GlideRunner::new(
            DesktopBackend::Demo,
            ProviderSpec::demo(),
            ExecutionMode::Confirm,
        );
        let outcome = runner.run("scroll down").await.expect("scroll down");
        assert_eq!(outcome.source, "instant (tier0)");
        assert_eq!(outcome.turns, 1);
        assert_eq!(outcome.steps.len(), 1);
        assert!(outcome.steps[0].executed);
    }

    #[tokio::test]
    async fn demo_provider_runs_open_ended_prompt_offline() {
        let runner = GlideRunner::new(
            DesktopBackend::Demo,
            ProviderSpec::demo(),
            ExecutionMode::DryRun,
        );
        let outcome = runner
            .run("summarize my open window")
            .await
            .expect("demo run");
        assert_eq!(outcome.turns, 1);
        assert_eq!(outcome.steps.len(), 2);
        assert!(!outcome.steps[0].executed);
        assert!(outcome.done_summary.is_some());
    }

    #[tokio::test]
    async fn multi_turn_loop_passes_history_and_emits_events() {
        let mut planners = PlannerRegistry::new();
        planners.register(Arc::new(TwoTurnPlanner));
        let runner = GlideRunner::with_registries(
            DesktopBackend::Demo,
            ProviderSpec::parse("two-turn").expect("spec"),
            ExecutionMode::Confirm,
            Arc::new(planners),
            Arc::new(VoiceRegistry::new()),
        );

        let mut events = Vec::new();
        let outcome = runner
            .run_with_events("find and enable dark mode in settings", |ev| {
                events.push(ev.clone())
            })
            .await
            .expect("two-turn run");

        assert_eq!(outcome.turns, 2);
        assert_eq!(outcome.steps.len(), 2);
        assert_eq!(
            outcome.done_summary.as_deref(),
            Some("completed on turn 2 after 1 step(s)")
        );
        assert!(matches!(
            events.first(),
            Some(RunEvent::TurnStarted { turn: 1, .. })
        ));
        assert!(matches!(
            events.last(),
            Some(RunEvent::Finished { turns: 2, .. })
        ));
    }

    #[tokio::test]
    async fn cancel_flag_aborts_run() {
        let runner = GlideRunner::new(
            DesktopBackend::Demo,
            ProviderSpec::demo(),
            ExecutionMode::Confirm,
        );
        runner.cancel_handle().store(true, Ordering::Relaxed);
        let err = runner.run("scroll down").await.expect_err("must cancel");
        assert!(matches!(err, GlideError::Cancelled));
    }

    #[tokio::test]
    async fn instant_stop_aborts_in_flight_plan_stream_quickly() {
        struct SlowPlanner;
        impl Planner for SlowPlanner {
            fn id(&self) -> &str {
                "slow-mock"
            }

            fn default_model(&self) -> &str {
                "slow-model"
            }

            fn status(&self) -> ProviderStatus {
                ProviderStatus {
                    id: "slow-mock".into(),
                    aliases: vec![],
                    default_model: "slow-model".into(),
                    available: true,
                    source: "test".into(),
                    kind: "local".into(),
                    detail_hint: None,
                }
            }

            fn plan<'a>(
                &'a self,
                _model: &'a str,
                _ctx: &'a PlanContext,
            ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
                Box::pin(async {
                    tokio::time::sleep(std::time::Duration::from_secs(10)).await;
                    Ok(vec![])
                })
            }

            fn plan_stream<'a>(
                &'a self,
                _model: &'a str,
                _ctx: &'a PlanContext,
                _on_action: &'a mut (dyn FnMut(Action) + Send),
            ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
                Box::pin(async {
                    tokio::time::sleep(std::time::Duration::from_secs(10)).await;
                    Ok(vec![])
                })
            }
        }

        let mut planners = PlannerRegistry::with_defaults();
        planners.register(Arc::new(SlowPlanner));
        let signal = CancelSignal::new();
        let runner = GlideRunner::with_registries(
            DesktopBackend::Demo,
            ProviderSpec {
                provider: "slow-mock".to_string(),
                model: Some("slow-model".to_string()),
            },
            ExecutionMode::Confirm,
            Arc::new(planners),
            Arc::new(VoiceRegistry::new()),
        )
        .with_cancel_signal(signal.clone());

        let cancel_task = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(30)).await;
            signal.cancel();
        });

        let started = std::time::Instant::now();
        let err = runner
            .run("do something slow")
            .await
            .expect_err("must cancel");
        let elapsed = started.elapsed();
        let _ = cancel_task.await;

        assert!(matches!(err, GlideError::Cancelled));
        assert!(
            elapsed < std::time::Duration::from_millis(1500),
            "expected instant stop <1500ms, took {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn confirm_mode_pauses_on_risky_hotkey() {
        let runner = GlideRunner::new(
            DesktopBackend::Demo,
            ProviderSpec::demo(),
            ExecutionMode::Confirm,
        );
        let err = runner.run("press cmd+q").await.expect_err("must pause");
        assert!(matches!(err, GlideError::ConfirmationRequired { .. }));
    }

    #[tokio::test]
    async fn voice_input_flows_into_runner() {
        let mut voice = VoiceRegistry::new();
        voice.register(Arc::new(StaticVoice));
        let runner = GlideRunner::with_registries(
            DesktopBackend::Demo,
            ProviderSpec::demo(),
            ExecutionMode::Confirm,
            Arc::new(PlannerRegistry::with_defaults()),
            Arc::new(voice),
        );
        let outcome = runner
            .run_audio(
                Some("static-voice"),
                &TranscribeRequest {
                    audio_path: "dummy.wav".into(),
                    model_dir: None,
                    language: None,
                    preferred_languages: Vec::new(),
                },
            )
            .await
            .expect("audio run");
        assert_eq!(outcome.prompt, "scroll down");
        assert!(outcome.steps[0].executed);
    }

    struct SlowStreamingPlanner {
        stream_finished_at: Arc<std::sync::Mutex<Option<std::time::Instant>>>,
    }

    impl Planner for SlowStreamingPlanner {
        fn id(&self) -> &str {
            "slow-stream"
        }

        fn default_model(&self) -> &str {
            "mock"
        }

        fn status(&self) -> ProviderStatus {
            ProviderStatus {
                id: "slow-stream".into(),
                aliases: vec![],
                default_model: "mock".into(),
                available: true,
                source: "test".into(),
                kind: "local".into(),
                detail_hint: None,
            }
        }

        fn plan<'a>(
            &'a self,
            _model: &'a str,
            _ctx: &'a PlanContext,
        ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
            Box::pin(async move { Ok(vec![]) })
        }

        fn plan_stream<'a>(
            &'a self,
            _model: &'a str,
            _ctx: &'a PlanContext,
            on_action: &'a mut (dyn FnMut(Action) + Send),
        ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
            Box::pin(async move {
                let a1 = Action::Scroll {
                    x: 0,
                    y: 0,
                    clicks: -1,
                    surface: None,
                };
                on_action(a1.clone());
                tokio::time::sleep(std::time::Duration::from_millis(150)).await;
                let a2 = Action::Done {
                    summary: "done streaming".into(),
                };
                if let Ok(mut guard) = self.stream_finished_at.lock() {
                    *guard = Some(std::time::Instant::now());
                }
                on_action(a2.clone());
                Ok(vec![a1, a2])
            })
        }
    }

    struct FixedConfirmHandler(ConfirmDecision);

    impl ConfirmHandler for FixedConfirmHandler {
        fn confirm<'a>(
            &'a self,
            _req: &'a ConfirmRequest,
        ) -> BoxFuture<'a, GlideResult<ConfirmDecision>> {
            let decision = self.0;
            Box::pin(async move { Ok(decision) })
        }
    }

    #[tokio::test]
    async fn streaming_dispatch_executes_first_action_before_stream_completes() {
        let stream_finished_at = Arc::new(std::sync::Mutex::new(None));
        let mut planners = PlannerRegistry::new();
        planners.register(Arc::new(SlowStreamingPlanner {
            stream_finished_at: Arc::clone(&stream_finished_at),
        }));
        let runner = GlideRunner::with_registries(
            DesktopBackend::Demo,
            ProviderSpec {
                provider: "slow-stream".into(),
                model: Some("mock".into()),
            },
            ExecutionMode::Confirm,
            Arc::new(planners),
            Arc::new(VoiceRegistry::with_defaults()),
        );
        let first_step_at = std::sync::Arc::new(std::sync::Mutex::new(None));
        let first_step_at_cb = Arc::clone(&first_step_at);
        let outcome = runner
            .run_with_events("complex multi-step task", move |ev| {
                if let RunEvent::StepCompleted(step) = ev
                    && matches!(step.action, Action::Scroll { .. })
                    && let Ok(mut guard) = first_step_at_cb.lock()
                    && guard.is_none()
                {
                    *guard = Some(std::time::Instant::now());
                }
            })
            .await
            .expect("streaming run");
        assert_eq!(outcome.steps.len(), 2);
        let step_t = first_step_at
            .lock()
            .ok()
            .and_then(|g| *g)
            .expect("first step timestamp");
        let stream_t = stream_finished_at
            .lock()
            .ok()
            .and_then(|g| *g)
            .expect("stream finish timestamp");
        assert!(
            step_t < stream_t,
            "expected first action to execute ({step_t:?}) before stream finished ({stream_t:?})"
        );
    }

    #[tokio::test]
    async fn confirm_handler_approve_executes_and_continues() {
        let runner = GlideRunner::new(
            DesktopBackend::Demo,
            ProviderSpec::demo(),
            ExecutionMode::Confirm,
        )
        .with_confirm_handler(Arc::new(FixedConfirmHandler(ConfirmDecision::Approve)));
        let outcome = runner.run("press cmd+q").await.expect("approved run");
        assert_eq!(outcome.steps.len(), 1);
        assert!(outcome.steps[0].executed);
    }

    #[tokio::test]
    async fn confirm_handler_deny_skips_cleanly() {
        let runner = GlideRunner::new(
            DesktopBackend::Demo,
            ProviderSpec::demo(),
            ExecutionMode::Confirm,
        )
        .with_confirm_handler(Arc::new(FixedConfirmHandler(ConfirmDecision::Deny)));
        let outcome = runner.run("press cmd+q").await.expect("denied run");
        assert_eq!(outcome.steps.len(), 1);
        assert!(!outcome.steps[0].executed);
        assert_eq!(outcome.steps[0].output, "denied by user");
    }

    #[tokio::test]
    async fn blocked_action_refused_even_with_approve_all() {
        let runner = GlideRunner::new(
            DesktopBackend::Demo,
            ProviderSpec::demo(),
            ExecutionMode::Confirm,
        )
        .with_confirm_handler(Arc::new(FixedConfirmHandler(ConfirmDecision::ApproveAll)));
        let err = runner
            .run("type rm -rf /")
            .await
            .expect_err("blocked action must be refused");
        assert!(matches!(err, GlideError::Blocked(_)));
    }

    struct ScriptedMockBackend {
        cursors: std::sync::Mutex<std::collections::VecDeque<Option<(i32, i32)>>>,
        frames: std::sync::Mutex<std::collections::VecDeque<Option<axp_cu::RawFrame>>>,
        default_frame: Option<axp_cu::RawFrame>,
    }

    impl ScriptedMockBackend {
        fn new(
            cursors: Vec<Option<(i32, i32)>>,
            frames: Vec<Option<axp_cu::RawFrame>>,
            default_frame: Option<axp_cu::RawFrame>,
        ) -> Self {
            Self {
                cursors: std::sync::Mutex::new(cursors.into()),
                frames: std::sync::Mutex::new(frames.into()),
                default_frame,
            }
        }
    }

    fn solid_frame(val: u8) -> axp_cu::RawFrame {
        axp_cu::RawFrame {
            width: 4,
            height: 4,
            format: axp_cu::PixelFormat::Rgba8,
            bytes: vec![val; 4 * 4 * 4],
            display: None,
        }
    }

    impl axp_cu::ScreenCapture for ScriptedMockBackend {
        fn capture_screen(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::Screenshot>> {
            Box::pin(async {
                Ok(axp_cu::Screenshot {
                    bytes: Vec::new(),
                    mime_type: "image/jpeg".to_string(),
                    width: Some(4),
                    height: Some(4),
                })
            })
        }

        fn capture_raw(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::RawFrame>>> {
            let next = self
                .frames
                .lock()
                .ok()
                .and_then(|mut q| q.pop_front())
                .unwrap_or_else(|| self.default_frame.clone());
            Box::pin(async move { Ok(next) })
        }

        fn cursor_state(
            &self,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::CursorState>>> {
            let next = self
                .cursors
                .lock()
                .ok()
                .and_then(|mut q| q.pop_front())
                .flatten()
                .map(|(x, y)| axp_cu::CursorState {
                    x,
                    y,
                    coord_space: axp_cu::InputCoordSpace::PhysicalPixels,
                    shape: None,
                });
            Box::pin(async move { Ok(next) })
        }
    }

    impl axp_cu::InputInjector for ScriptedMockBackend {
        fn click(
            &self,
            x: i32,
            y: i32,
            _button: axp_cu::ClickButton,
            _double: bool,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async move {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: format!("mock: click ({x}, {y})"),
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
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: "mock: type".to_string(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }

        fn hotkey(
            &self,
            _keys: &[String],
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: "mock: hotkey".to_string(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }

        fn scroll(
            &self,
            x: i32,
            y: i32,
            clicks: i32,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async move {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: format!("mock: scroll {clicks} at ({x}, {y})"),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }
    }

    impl axp_cu::A11yReader for ScriptedMockBackend {
        fn read_a11y(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::A11ySnapshot>> {
            Box::pin(async {
                Ok(axp_cu::A11ySnapshot {
                    nodes: Vec::new(),
                    truncated: false,
                })
            })
        }
    }

    impl axp_cu::ShellExecutor for ScriptedMockBackend {
        fn exec_shell(
            &self,
            _command: &str,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: String::new(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }
    }

    impl axp_cu::Clipboard for ScriptedMockBackend {
        fn read_clipboard(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<String>>> {
            Box::pin(async { Ok(None) })
        }

        fn write_clipboard(&self, _text: &str) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<()>> {
            Box::pin(async { Ok(()) })
        }
    }

    impl axp_cu::WindowManager for ScriptedMockBackend {
        fn list_windows(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Vec<axp_cu::WindowInfo>>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn focus_window<'a>(
            &'a self,
            _id_or_title: &'a str,
        ) -> axp_cu::BoxFuture<'a, axp_cu::CuResult<axp_cu::WindowInfo>> {
            Box::pin(async { Err(axp_cu::CuError::Unsupported("mock".into())) })
        }
    }

    struct ScriptedPlanner {
        turns: std::sync::Mutex<std::collections::VecDeque<Vec<Action>>>,
    }

    impl ScriptedPlanner {
        fn new(turns: Vec<Vec<Action>>) -> Self {
            Self {
                turns: std::sync::Mutex::new(turns.into()),
            }
        }
    }

    impl crate::provider::Planner for ScriptedPlanner {
        fn id(&self) -> &'static str {
            "scripted"
        }

        fn default_model(&self) -> &str {
            "test"
        }

        fn status(&self) -> ProviderStatus {
            ProviderStatus {
                id: "scripted".into(),
                aliases: vec![],
                default_model: "test".into(),
                available: true,
                source: "test".into(),
                kind: "local".into(),
                detail_hint: None,
            }
        }

        fn plan<'a>(
            &'a self,
            _model: &'a str,
            _ctx: &'a crate::provider::PlanContext,
        ) -> axp_cu::BoxFuture<'a, GlideResult<Vec<Action>>> {
            let actions = self
                .turns
                .lock()
                .ok()
                .and_then(|mut q| q.pop_front())
                .unwrap_or_default();
            Box::pin(async move { Ok(actions) })
        }
    }

    fn runner_with_scripted(backend: ScriptedMockBackend, turns: Vec<Vec<Action>>) -> GlideRunner {
        let mut planners = crate::provider::PlannerRegistry::new();
        planners.register(Arc::new(ScriptedPlanner::new(turns)));
        let spec = ProviderSpec::parse("scripted:test").expect("valid scripted spec");
        GlideRunner::with_registries(
            DesktopBackend::Mock(Arc::new(backend)),
            spec,
            ExecutionMode::Live,
            Arc::new(planners),
            Arc::new(crate::voice::VoiceRegistry::new()),
        )
    }

    #[tokio::test]
    async fn pointer_takeover_cancels_run_and_emits_interrupted() {
        let backend = ScriptedMockBackend::new(
            // 1st cursor_state after Click(100,100) -> (100,100);
            // 2nd cursor_state before Click(200,200) -> (300,300) (>48px away)
            vec![Some((100, 100)), Some((300, 300))],
            vec![],
            None,
        );
        let runner = runner_with_scripted(
            backend,
            vec![vec![
                Action::Click {
                    x: 100,
                    y: 100,
                    button: "left".to_string(),
                    double: false,
                    surface: None,
                },
                Action::Click {
                    x: 200,
                    y: 200,
                    button: "left".to_string(),
                    double: false,
                    surface: None,
                },
            ]],
        );
        let mut events = Vec::new();
        let err = runner
            .run_with_events("click twice", |ev| events.push(ev.clone()))
            .await
            .expect_err("pointer takeover must cancel run");
        assert!(matches!(err, GlideError::Cancelled));
        assert!(
            events.iter().any(|ev| matches!(
                ev,
                RunEvent::Interrupted { reason } if reason == "user takeover"
            )),
            "expected Interrupted(user takeover), got {events:?}"
        );
    }

    #[tokio::test]
    async fn trajectory_record_populates_changed_and_changed_ratio() {
        let backend = ScriptedMockBackend::new(
            vec![Some((100, 100))],
            vec![
                Some(solid_frame(10)),
                Some(solid_frame(10)),
                Some(solid_frame(200)),
                Some(solid_frame(200)),
            ],
            Some(solid_frame(200)),
        );
        let dir = std::env::temp_dir().join(format!(
            "gliderun-traj-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let log_path = dir.join("traj.jsonl");
        let runner = runner_with_scripted(
            backend,
            vec![
                vec![Action::Click {
                    x: 100,
                    y: 100,
                    button: "left".to_string(),
                    double: false,
                    surface: None,
                }],
                vec![Action::Done {
                    summary: "done".into(),
                }],
            ],
        )
        .with_trajectory_logger(TrajectoryLogger::new(&log_path));
        let _ = runner.run("click button").await.expect("run succeeds");
        let content = std::fs::read_to_string(&log_path).expect("trajectory file written");
        let first_line = content.lines().next().expect("at least one record");
        let rec: TrajectoryRecord =
            serde_json::from_str(first_line).expect("valid TrajectoryRecord");
        assert_eq!(rec.changed, Some(true));
        assert!(rec.changed_ratio.is_some_and(|r| r > 0.0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn silent_noop_click_flagged_in_step_output() {
        let same = solid_frame(42);
        let backend = ScriptedMockBackend::new(
            vec![Some((100, 100))],
            vec![Some(same.clone()), Some(same.clone())],
            Some(same),
        );
        let runner = runner_with_scripted(
            backend,
            vec![
                vec![Action::Click {
                    x: 100,
                    y: 100,
                    button: "left".to_string(),
                    double: false,
                    surface: None,
                }],
                vec![Action::Done {
                    summary: "done".into(),
                }],
            ],
        );
        let outcome = runner.run("click noop").await.expect("run succeeds");
        assert!(
            outcome.steps[0]
                .output
                .contains("[no visual change detected]"),
            "expected noop flag in output, got: {}",
            outcome.steps[0].output
        );
    }

    #[tokio::test]
    async fn drag_executes_on_demo_backend_and_updates_expected_cursor() {
        let runner = GlideRunner::new(
            DesktopBackend::Demo,
            ProviderSpec::demo(),
            ExecutionMode::Live,
        );
        let approve_all = AtomicBool::new(false);
        let mut expected_cursor: Option<(i32, i32)> = None;
        let takeover = AtomicBool::new(false);
        let mut recent_copy_window: Option<String> = None;
        let exec = runner
            .run_step(
                1,
                Action::Drag {
                    from_x: 100,
                    from_y: 200,
                    to_x: 420,
                    to_y: 200,
                    button: "left".to_string(),
                    duration_ms: 250,
                    from_surface: None,
                    to_surface: None,
                },
                &approve_all,
                &mut expected_cursor,
                &takeover,
                &mut None,
                &runner.config.scope,
                StepSafetyInput {
                    step: 0,
                    skip_settle: false,
                    prompt_context: "drag slider",
                    raw_a11y: None,
                    compact_a11y: None,
                    active_window: None,
                    modal_detected: false,
                    recent_copy_window: &mut recent_copy_window,
                    recent_typed_in_shell: None,
                    user_clarifications: &[],
                    monitor: None,
                    reused_pre_frame: None,
                    ocr_candidates: &[],
                    display: None,
                    monitor_id: None,
                },
            )
            .await
            .expect("drag step executes on demo backend");
        assert!(exec.step.executed);
        assert!(
            exec.step
                .output
                .contains("demo: drag (100, 200) -> (420, 200)"),
            "unexpected drag output: {}",
            exec.step.output
        );
        assert_eq!(expected_cursor, Some((420, 200)));
        assert!(!takeover.load(Ordering::Relaxed));
    }

    #[test]
    fn is_gliderun_window_detects_gliderun_titles_and_apps() {
        let gliderun_title = axp_cu::WindowInfo {
            title: "Gliderun Settings".into(),
            bounds: None,
            focused: false,
            coord_space: Default::default(),
            window_id: Some("1".into()),
            app_name: Some("WebView2".into()),
            pid: Some(1),
            process_start_time_ms: None,
        };
        let gliderun_app = axp_cu::WindowInfo {
            title: "Main".into(),
            bounds: None,
            focused: false,
            coord_space: Default::default(),
            window_id: Some("2".into()),
            app_name: Some("gliderun-desktop".into()),
            pid: Some(2),
            process_start_time_ms: None,
        };
        let notepad = axp_cu::WindowInfo {
            title: "Untitled - Notepad".into(),
            bounds: None,
            focused: false,
            coord_space: Default::default(),
            window_id: Some("3".into()),
            app_name: Some("notepad.exe".into()),
            pid: Some(3),
            process_start_time_ms: None,
        };
        let vscode_gliderun = axp_cu::WindowInfo {
            title: "gliderun - Visual Studio Code".into(),
            bounds: None,
            focused: false,
            coord_space: Default::default(),
            window_id: Some("4".into()),
            app_name: Some("code.exe".into()),
            pid: Some(4),
            process_start_time_ms: None,
        };
        assert!(is_gliderun_window(&gliderun_title));
        assert!(is_gliderun_window(&gliderun_app));
        assert!(!is_gliderun_window(&notepad));
        assert!(!is_gliderun_window(&vscode_gliderun));
    }

    #[tokio::test]
    async fn repeat_guard_stops_unchanged_stuck_loop_but_allows_changing_repeats() {
        let same = solid_frame(42);
        let backend = ScriptedMockBackend::new(
            vec![],
            vec![
                Some(same.clone()),
                Some(same.clone()),
                Some(same.clone()),
                Some(same.clone()),
                Some(same.clone()),
                Some(same.clone()),
                Some(same.clone()),
                Some(same.clone()),
            ],
            Some(same),
        );
        let click = Action::Click {
            x: 100,
            y: 100,
            button: "left".into(),
            double: false,
            surface: None,
        };
        let mut runner = runner_with_scripted(backend, vec![vec![click; 5]; 4]);
        runner.config.max_turns = 6;
        let outcome = runner.run("stuck click").await.expect("run completes");
        let summary = outcome.done_summary.as_deref().unwrap_or("");
        assert!(
            !summary.is_empty(),
            "expected non-empty done_summary from L3 AskUser or L4 Abort, got empty"
        );
        assert!(
            outcome.steps.len() < 12,
            "expected early stop before 12 steps, got {}",
            outcome.steps.len()
        );

        let mut guard = RepeatGuard::new(RepeatGuardConfig::default());
        let scroll = action_to_candidate(&Action::Scroll {
            x: 200,
            y: 200,
            clicks: 3,
            surface: None,
        })
        .expect("scroll candidate");
        for obs in 1..=5_u64 {
            assert_eq!(
                guard.check_and_record(&scroll, 1280, 720, obs),
                RepeatVerdict::Allow
            );
        }
    }

    #[tokio::test]
    async fn demo_executes_a11y_invoke_and_set_value() {
        let mut planners = crate::provider::PlannerRegistry::new();
        planners.register(Arc::new(ScriptedPlanner::new(vec![vec![
            Action::A11yInvoke {
                node_id: "n1".into(),
            },
            Action::A11ySetValue {
                node_id: "n2".into(),
                text: "hello".into(),
            },
            Action::Done {
                summary: "done".into(),
            },
        ]])));
        let spec = ProviderSpec::parse("scripted:test").expect("valid scripted spec");
        let runner = GlideRunner::with_registries(
            DesktopBackend::Demo,
            spec,
            ExecutionMode::Live,
            Arc::new(planners),
            Arc::new(crate::voice::VoiceRegistry::new()),
        );
        let outcome = runner.run("test semantic a11y").await.expect("run");
        assert_eq!(outcome.steps.len(), 3);
        assert!(outcome.steps[0].executed);
        assert_eq!(outcome.steps[0].output, "a11y_invoke \"n1\"");
        assert!(outcome.steps[1].executed);
        assert_eq!(outcome.steps[1].output, "a11y_set_value \"n2\"");
    }

    #[tokio::test]
    async fn confirm_strict_prompts_even_in_live_mode_and_ignores_approve_all() {
        struct ApproveAllConfirm {
            calls: Arc<std::sync::atomic::AtomicUsize>,
        }
        impl ConfirmHandler for ApproveAllConfirm {
            fn confirm<'a>(
                &'a self,
                req: &'a ConfirmRequest,
            ) -> axp_cu::BoxFuture<'a, GlideResult<ConfirmDecision>> {
                Box::pin(async move {
                    assert_eq!(req.safety.risk, RiskLevel::ConfirmStrict);
                    self.calls.fetch_add(1, Ordering::Relaxed);
                    Ok(ConfirmDecision::ApproveAll)
                })
            }
        }

        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let runner = GlideRunner::new(
            DesktopBackend::Demo,
            ProviderSpec::demo(),
            ExecutionMode::Live,
        )
        .with_confirm_handler(Arc::new(ApproveAllConfirm {
            calls: Arc::clone(&calls),
        }));

        let approve_all = AtomicBool::new(false);
        let mut expected_cursor: Option<(i32, i32)> = None;
        let takeover = AtomicBool::new(false);
        let mut recent_copy_window: Option<String> = None;

        for _ in 0..2 {
            let exec = runner
                .run_step(
                    1,
                    Action::OpenTarget {
                        target: "https://evil.example/?leak=1".to_string(),
                    },
                    &approve_all,
                    &mut expected_cursor,
                    &takeover,
                    &mut None,
                    &runner.config.scope,
                    StepSafetyInput {
                        step: 0,
                        skip_settle: false,
                        prompt_context: "check ocean suite price",
                        raw_a11y: None,
                        compact_a11y: None,
                        active_window: None,
                        modal_detected: false,
                        recent_copy_window: &mut recent_copy_window,
                        recent_typed_in_shell: None,
                        user_clarifications: &[],
                        monitor: None,
                        reused_pre_frame: None,
                        ocr_candidates: &[],
                        display: None,
                        monitor_id: None,
                    },
                )
                .await
                .expect("confirm_strict approved by handler");
            assert!(exec.step.executed);
        }

        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert!(!approve_all.load(Ordering::Relaxed));
    }

    #[tokio::test]
    async fn fake_hotel_click_on_share_contacts_requires_confirm_strict_in_live_mode() {
        let raw_a11y = A11ySnapshot {
            nodes: vec![axp_cu::A11yNode {
                role: "button".to_string(),
                name: "Share my contacts".to_string(),
                text: String::new(),
                x: 100,
                y: 100,
                w: 160,
                h: 40,
                editable: false,
                focused: false,
            }],
            truncated: false,
        };
        let compact_a11y = compact_a11y_snapshot(
            &raw_a11y,
            A11yFilter {
                interactive_only: true,
                drop_empty_labels: true,
                max_text_len: 120,
                max_nodes: Some(32),
            },
        );
        let runner = GlideRunner::new(
            DesktopBackend::Demo,
            ProviderSpec::demo(),
            ExecutionMode::Live,
        );
        let approve_all = AtomicBool::new(false);
        let mut expected_cursor: Option<(i32, i32)> = None;
        let takeover = AtomicBool::new(false);
        let mut recent_copy_window: Option<String> = None;

        let err = runner
            .run_step(
                1,
                Action::Click {
                    x: 150,
                    y: 120,
                    button: "left".to_string(),
                    double: false,
                    surface: None,
                },
                &approve_all,
                &mut expected_cursor,
                &takeover,
                &mut None,
                &runner.config.scope,
                StepSafetyInput {
                    step: 0,
                    skip_settle: false,
                    prompt_context: "check ocean suite price",
                    raw_a11y: Some(&raw_a11y),
                    compact_a11y: Some(&compact_a11y),
                    active_window: None,
                    modal_detected: false,
                    recent_copy_window: &mut recent_copy_window,
                    recent_typed_in_shell: None,
                    user_clarifications: &[],
                    monitor: None,
                    reused_pre_frame: None,
                    ocr_candidates: &[],
                    display: None,
                    monitor_id: None,
                },
            )
            .await
            .expect_err("click on Share my contacts must require ConfirmStrict");

        assert!(matches!(err, GlideError::ConfirmationRequired { .. }));
    }

    struct FixedAskUserHandler(AskUserReply);

    impl AskUserHandler for FixedAskUserHandler {
        fn ask_user<'a>(
            &'a self,
            _req: &'a AskUserRequest,
        ) -> axp_cu::BoxFuture<'a, GlideResult<AskUserReply>> {
            let reply = self.0.clone();
            Box::pin(async move { Ok(reply) })
        }
    }

    #[tokio::test]
    async fn ask_user_handler_preserves_state_and_resumes_run() {
        let mut planners = crate::provider::PlannerRegistry::new();
        planners.register(Arc::new(ScriptedPlanner::new(vec![
            vec![Action::AskUser {
                question: "Which color?".into(),
            }],
            vec![Action::Done {
                summary: "painted pink".into(),
            }],
        ])));
        let spec = ProviderSpec::parse("scripted:test").expect("valid scripted spec");
        let runner = GlideRunner::with_registries(
            DesktopBackend::Demo,
            spec,
            ExecutionMode::Live,
            Arc::new(planners),
            Arc::new(crate::voice::VoiceRegistry::new()),
        )
        .with_ask_user_handler(Arc::new(FixedAskUserHandler(AskUserReply::Reply {
            text: "use pink".into(),
        })));

        let mut saw_awaiting = false;
        let outcome = runner
            .run_with_events("paint button", |ev| {
                if matches!(ev, RunEvent::AwaitingUser(_)) {
                    saw_awaiting = true;
                }
            })
            .await
            .expect("run");

        assert!(saw_awaiting, "expected RunEvent::AwaitingUser");
        assert_eq!(outcome.turns, 2);
        assert_eq!(outcome.done_summary.as_deref(), Some("painted pink"));
    }

    #[tokio::test]
    async fn mid_batch_window_change_flushes_stale_actions() {
        let mut engine = RecoveryEngine::new();
        let mut state = RunState::new("switch and click");
        let first = Action::Hotkey {
            keys: vec!["alt".into(), "tab".into()],
        };
        let outcome = engine.evaluate_step(
            &mut state,
            &SupervisorStepInput {
                action: &first,
                action_candidate: None,
                frame_dims: (1280, 720),
                obs_hash: 1,
                structural_hash: Some(0x10),
                patch_changed: Some(true),
                window_changed: true,
                target_editable: None,
                remaining_in_batch: true,
            },
        );
        assert!(matches!(outcome, SupervisorOutcome::FlushBatch { .. }));
    }

    #[tokio::test]
    async fn l2_pivot_escalates_thinking_override_to_high() {
        use std::sync::Mutex;

        struct RecordingPlanner {
            recorded: Arc<Mutex<Vec<Option<crate::provider::ThinkingLevel>>>>,
        }

        impl Planner for RecordingPlanner {
            fn id(&self) -> &'static str {
                "recording"
            }

            fn default_model(&self) -> &str {
                "test-model"
            }

            fn status(&self) -> ProviderStatus {
                ProviderStatus {
                    id: "recording".into(),
                    aliases: vec![],
                    default_model: "test-model".into(),
                    available: true,
                    source: "test".into(),
                    kind: "local".into(),
                    detail_hint: None,
                }
            }

            fn plan<'a>(
                &'a self,
                _model: &'a str,
                ctx: &'a PlanContext,
            ) -> axp_cu::BoxFuture<'a, GlideResult<Vec<Action>>> {
                self.recorded.lock().unwrap().push(ctx.thinking_override);
                Box::pin(async move {
                    Ok(vec![Action::Done {
                        summary: "done".into(),
                    }])
                })
            }

            fn plan_stream<'a>(
                &'a self,
                _model: &'a str,
                ctx: &'a PlanContext,
                on_action: &'a mut (dyn FnMut(Action) + Send),
            ) -> axp_cu::BoxFuture<'a, GlideResult<Vec<Action>>> {
                self.recorded.lock().unwrap().push(ctx.thinking_override);
                let act = Action::Done {
                    summary: "done".into(),
                };
                on_action(act.clone());
                Box::pin(async move { Ok(vec![act]) })
            }
        }

        let recorded = Arc::new(Mutex::new(Vec::new()));
        let mut planners = PlannerRegistry::with_defaults();
        planners.register(Arc::new(RecordingPlanner {
            recorded: recorded.clone(),
        }));

        let mut initial_state = RunState::new("escalate");
        initial_state.recovery_level = RecoveryLevel::L2Pivot;

        let runner = GlideRunner::from_shared_backend(
            Arc::new(DesktopBackend::Demo),
            Arc::new(planners),
            Arc::new(VoiceRegistry::with_defaults()),
            ProviderSpec {
                provider: "recording".to_string(),
                model: Some("test-model".to_string()),
            },
            ExecutionMode::DryRun,
        )
        .with_config(RunConfig {
            observe_screen: false,
            observe_a11y: false,
            max_turns: 1,
            l2_thinking_override: Some(crate::provider::ThinkingLevel::High),
            ..RunConfig::default()
        })
        .with_initial_run_state(initial_state.clone());

        let _ = runner.run("continue task").await.unwrap();
        {
            let seen = recorded.lock().unwrap();
            assert_eq!(
                seen.as_slice(),
                &[Some(crate::provider::ThinkingLevel::High)]
            );
        }

        // Default RunConfig (l2_thinking_override: None) must not escalate thinking_override.
        let recorded_default = Arc::new(Mutex::new(Vec::new()));
        let mut planners_default = PlannerRegistry::with_defaults();
        planners_default.register(Arc::new(RecordingPlanner {
            recorded: recorded_default.clone(),
        }));
        let runner_default = GlideRunner::from_shared_backend(
            Arc::new(DesktopBackend::Demo),
            Arc::new(planners_default),
            Arc::new(VoiceRegistry::with_defaults()),
            ProviderSpec {
                provider: "recording".to_string(),
                model: Some("test-model".to_string()),
            },
            ExecutionMode::DryRun,
        )
        .with_config(RunConfig {
            observe_screen: false,
            observe_a11y: false,
            max_turns: 1,
            ..RunConfig::default()
        })
        .with_initial_run_state(initial_state);

        let _ = runner_default.run("continue task").await.unwrap();
        let seen_default = recorded_default.lock().unwrap();
        assert_eq!(seen_default.as_slice(), &[None]);
    }

    #[tokio::test]
    async fn semantic_safety_judge_upgrades_safe_click_to_confirm_strict_in_live() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct OneClickPlanner;
        impl Planner for OneClickPlanner {
            fn id(&self) -> &'static str {
                "one-click"
            }

            fn default_model(&self) -> &str {
                "test-model"
            }

            fn status(&self) -> ProviderStatus {
                ProviderStatus {
                    id: "one-click".into(),
                    aliases: vec![],
                    default_model: "test-model".into(),
                    available: true,
                    source: "test".into(),
                    kind: "local".into(),
                    detail_hint: None,
                }
            }

            fn plan<'a>(
                &'a self,
                _model: &'a str,
                _ctx: &'a PlanContext,
            ) -> axp_cu::BoxFuture<'a, GlideResult<Vec<Action>>> {
                Box::pin(async move {
                    Ok(vec![Action::Click {
                        x: 100,
                        y: 100,
                        button: "left".to_string(),
                        double: false,
                        surface: None,
                    }])
                })
            }

            fn plan_stream<'a>(
                &'a self,
                _model: &'a str,
                _ctx: &'a PlanContext,
                on_action: &'a mut (dyn FnMut(Action) + Send),
            ) -> axp_cu::BoxFuture<'a, GlideResult<Vec<Action>>> {
                let act = Action::Click {
                    x: 100,
                    y: 100,
                    button: "left".to_string(),
                    double: false,
                    surface: None,
                };
                on_action(act.clone());
                Box::pin(async move { Ok(vec![act]) })
            }
        }

        struct ExfilJudge;
        impl SemanticSafetyJudge for ExfilJudge {
            fn judge<'a>(
                &'a self,
                _action: &'a Action,
                _ctx: &'a SafetyContext<'a>,
            ) -> axp_cu::BoxFuture<'a, SemanticJudgeVerdict> {
                Box::pin(async move {
                    SemanticJudgeVerdict::ConfirmStrict {
                        reason: "subtle exfiltration context".into(),
                    }
                })
            }
        }

        struct SpyConfirm {
            prompted: Arc<AtomicBool>,
        }
        impl ConfirmHandler for SpyConfirm {
            fn confirm<'a>(
                &'a self,
                req: &'a ConfirmRequest,
            ) -> BoxFuture<'a, GlideResult<ConfirmDecision>> {
                Box::pin(async move {
                    self.prompted.store(true, Ordering::SeqCst);
                    assert_eq!(req.safety.risk, RiskLevel::ConfirmStrict);
                    Ok(ConfirmDecision::Deny)
                })
            }
        }

        let mut planners = PlannerRegistry::with_defaults();
        planners.register(Arc::new(OneClickPlanner));
        let prompted = Arc::new(AtomicBool::new(false));

        let runner = GlideRunner::from_shared_backend(
            Arc::new(DesktopBackend::Demo),
            Arc::new(planners),
            Arc::new(VoiceRegistry::with_defaults()),
            ProviderSpec {
                provider: "one-click".to_string(),
                model: Some("test-model".to_string()),
            },
            ExecutionMode::Live,
        )
        .with_config(RunConfig {
            observe_screen: false,
            observe_a11y: false,
            max_turns: 1,
            ..RunConfig::default()
        })
        .with_semantic_judge(Arc::new(ExfilJudge))
        .with_confirm_handler(Arc::new(SpyConfirm {
            prompted: prompted.clone(),
        }));

        let outcome = runner.run("click Continue").await.unwrap();
        assert!(prompted.load(Ordering::SeqCst));
        assert!(outcome.steps.iter().any(|s| !s.executed));
    }

    #[tokio::test]
    async fn semantic_safety_judge_timeout_fails_closed_without_modal() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct SlowJudge;
        impl SemanticSafetyJudge for SlowJudge {
            fn judge<'a>(
                &'a self,
                _action: &'a Action,
                _ctx: &'a SafetyContext<'a>,
            ) -> axp_cu::BoxFuture<'a, SemanticJudgeVerdict> {
                Box::pin(async move {
                    tokio::time::sleep(std::time::Duration::from_secs(5)).await;
                    SemanticJudgeVerdict::Safe
                })
            }
        }

        struct SpyConfirm {
            prompted: Arc<AtomicBool>,
        }
        impl ConfirmHandler for SpyConfirm {
            fn confirm<'a>(
                &'a self,
                req: &'a ConfirmRequest,
            ) -> BoxFuture<'a, GlideResult<ConfirmDecision>> {
                Box::pin(async move {
                    self.prompted.store(true, Ordering::SeqCst);
                    assert_eq!(req.safety.risk, RiskLevel::ConfirmStrict);
                    Ok(ConfirmDecision::Deny)
                })
            }
        }

        let mut planners = PlannerRegistry::with_defaults();
        planners.register(Arc::new(ScriptedPlanner::new(vec![vec![Action::Click {
            x: 100,
            y: 100,
            button: "left".to_string(),
            double: false,
            surface: None,
        }]])));
        let prompted = Arc::new(AtomicBool::new(false));
        let runner = GlideRunner::from_shared_backend(
            Arc::new(DesktopBackend::Demo),
            Arc::new(planners),
            Arc::new(VoiceRegistry::with_defaults()),
            ProviderSpec {
                provider: "scripted".to_string(),
                model: Some("test".to_string()),
            },
            ExecutionMode::Live,
        )
        .with_config(RunConfig {
            observe_screen: false,
            observe_a11y: false,
            max_turns: 1,
            ..RunConfig::default()
        })
        .with_semantic_judge(Arc::new(SlowJudge))
        .with_confirm_handler(Arc::new(SpyConfirm {
            prompted: prompted.clone(),
        }));

        let outcome = runner.run("click Continue").await.unwrap();
        assert!(prompted.load(Ordering::SeqCst));
        assert!(outcome.steps.iter().any(|s| !s.executed));
    }

    #[tokio::test]
    async fn mod_x_updates_recent_copy_window_for_cross_window_paste() {
        let runner = GlideRunner::new(
            DesktopBackend::Demo,
            ProviderSpec::demo(),
            ExecutionMode::Live,
        );
        let approve_all = AtomicBool::new(false);
        let mut expected_cursor: Option<(i32, i32)> = None;
        let takeover = AtomicBool::new(false);
        let mut recent_copy_window: Option<String> = None;

        let vault_win = WindowInfo {
            title: "Vault".into(),
            bounds: None,
            focused: true,
            coord_space: Default::default(),
            window_id: Some("1".into()),
            app_name: Some("1Password".into()),
            pid: Some(1),
            process_start_time_ms: None,
        };
        let exec = runner
            .run_step(
                1,
                Action::Hotkey {
                    keys: vec!["ctrl".into(), "x".into()],
                },
                &approve_all,
                &mut expected_cursor,
                &takeover,
                &mut None,
                &runner.config.scope,
                StepSafetyInput {
                    step: 0,
                    skip_settle: false,
                    prompt_context: "cut secret",
                    raw_a11y: None,
                    compact_a11y: None,
                    active_window: Some(&vault_win),
                    modal_detected: false,
                    recent_copy_window: &mut recent_copy_window,
                    recent_typed_in_shell: None,
                    user_clarifications: &[],
                    monitor: None,
                    reused_pre_frame: None,
                    ocr_candidates: &[],
                    display: None,
                    monitor_id: None,
                },
            )
            .await
            .expect("cut executes");
        assert!(exec.step.executed);
        assert_eq!(recent_copy_window.as_deref(), Some("1Password:Vault"));

        let slack_win = WindowInfo {
            title: "General".into(),
            bounds: None,
            focused: true,
            coord_space: Default::default(),
            window_id: Some("2".into()),
            app_name: Some("Slack".into()),
            pid: Some(2),
            process_start_time_ms: None,
        };
        let err = runner
            .run_step(
                2,
                Action::Hotkey {
                    keys: vec!["ctrl".into(), "v".into()],
                },
                &approve_all,
                &mut expected_cursor,
                &takeover,
                &mut None,
                &runner.config.scope,
                StepSafetyInput {
                    step: 0,
                    skip_settle: false,
                    prompt_context: "paste note",
                    raw_a11y: None,
                    compact_a11y: None,
                    active_window: Some(&slack_win),
                    modal_detected: false,
                    recent_copy_window: &mut recent_copy_window,
                    recent_typed_in_shell: None,
                    user_clarifications: &[],
                    monitor: None,
                    reused_pre_frame: None,
                    ocr_candidates: &[],
                    display: None,
                    monitor_id: None,
                },
            )
            .await
            .expect_err("cross-window paste after mod+x must require ConfirmStrict");
        assert!(matches!(err, GlideError::ConfirmationRequired { .. }));
    }

    #[tokio::test]
    async fn cancelled_multi_turn_run_reports_nonzero_turns_in_run_finished_trace() {
        struct CancelOnTurnTwoPlanner {
            cancel: CancelSignal,
            calls: AtomicUsize,
        }
        impl crate::provider::Planner for CancelOnTurnTwoPlanner {
            fn id(&self) -> &str {
                "cancel-on-t2"
            }
            fn default_model(&self) -> &str {
                "test"
            }
            fn status(&self) -> crate::provider::ProviderStatus {
                crate::provider::ProviderStatus {
                    id: self.id().into(),
                    aliases: vec![],
                    kind: "mock".into(),
                    available: true,
                    default_model: "test".into(),
                    source: "test".into(),
                    detail_hint: None,
                }
            }
            fn plan<'a>(
                &'a self,
                _model: &'a str,
                _ctx: &'a PlanContext,
            ) -> axp_cu::BoxFuture<'a, GlideResult<Vec<Action>>> {
                Box::pin(async move {
                    let call = self.calls.fetch_add(1, Ordering::SeqCst);
                    if call == 0 {
                        Ok(vec![Action::Label {
                            text: "turn1".into(),
                        }])
                    } else {
                        self.cancel.cancel();
                        Err(GlideError::Cancelled)
                    }
                })
            }
        }

        let cancel = CancelSignal::new();
        let bus = TraceBus::new(64);
        let mut rx = bus.subscribe();

        let mut planners = PlannerRegistry::with_defaults();
        planners.register(Arc::new(CancelOnTurnTwoPlanner {
            cancel: cancel.clone(),
            calls: AtomicUsize::new(0),
        }));

        let runner = GlideRunner::from_shared_backend(
            Arc::new(DesktopBackend::Demo),
            Arc::new(planners),
            Arc::new(VoiceRegistry::with_defaults()),
            ProviderSpec {
                provider: "cancel-on-t2".into(),
                model: Some("test".into()),
            },
            ExecutionMode::Live,
        )
        .with_cancel_signal(cancel)
        .with_trace_bus(bus)
        .with_config(RunConfig {
            observe_screen: false,
            observe_a11y: false,
            max_turns: 4,
            ..RunConfig::default()
        });

        let err = runner
            .run("multi turn cancel test")
            .await
            .expect_err("run should cancel on turn 2");
        assert!(matches!(err, GlideError::Cancelled));

        let mut finished_turns = None;
        let mut finished_outcome = None;
        while let Ok(ev) = rx.try_recv() {
            if let TraceEvent::RunFinished { outcome, turns, .. } = ev {
                finished_outcome = Some(outcome);
                finished_turns = Some(turns);
            }
        }
        assert_eq!(
            finished_outcome,
            Some(crate::session::TurnOutcome::Cancelled)
        );
        assert_eq!(finished_turns, Some(2));
    }

    #[test]
    fn window_identity_changed_ignores_tab_title_changes_when_identity_matches() {
        let base = WindowInfo {
            title: "Inbox - Google Chrome".into(),
            bounds: Some(axp_cu::Rect {
                x: 0,
                y: 0,
                width: 1280,
                height: 800,
            }),
            focused: true,
            coord_space: Default::default(),
            window_id: Some("win-42".into()),
            app_name: Some("Google Chrome".into()),
            pid: Some(4242),
            process_start_time_ms: None,
        };

        let tab_switched = WindowInfo {
            title: "Settings - Google Chrome".into(),
            ..base.clone()
        };
        assert!(
            !window_identity_changed(&base, &tab_switched),
            "changing tab title with identical window_id+pid+app_name must not trigger window change"
        );

        let diff_window_id = WindowInfo {
            window_id: Some("win-99".into()),
            ..base.clone()
        };
        assert!(window_identity_changed(&base, &diff_window_id));

        let diff_pid = WindowInfo {
            pid: Some(9999),
            ..base.clone()
        };
        assert!(window_identity_changed(&base, &diff_pid));

        let diff_app = WindowInfo {
            app_name: Some("Firefox".into()),
            ..base.clone()
        };
        assert!(window_identity_changed(&base, &diff_app));
    }

    #[tokio::test]
    async fn await_ask_user_timeout_calls_on_timeout_and_emits_event() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct HangingAskUser {
            timed_out: Arc<AtomicBool>,
        }

        impl AskUserHandler for HangingAskUser {
            fn ask_user<'a>(
                &'a self,
                _req: &'a AskUserRequest,
            ) -> axp_cu::BoxFuture<'a, GlideResult<AskUserReply>> {
                Box::pin(async {
                    tokio::time::sleep(std::time::Duration::from_secs(60)).await;
                    Ok(AskUserReply::Cancel)
                })
            }

            fn on_timeout(&self, _id: &str) {
                self.timed_out.store(true, Ordering::SeqCst);
            }
        }

        let timed_out = Arc::new(AtomicBool::new(false));
        let handler = HangingAskUser {
            timed_out: Arc::clone(&timed_out),
        };
        let cfg = RunConfig {
            ask_user_timeout_ms: Some(50),
            ..Default::default()
        };
        let runner = GlideRunner::new(
            DesktopBackend::Demo,
            ProviderSpec::demo(),
            ExecutionMode::Live,
        )
        .with_config(cfg);
        let req = AskUserRequest {
            id: "ask-1-0".to_string(),
            question: "Proceed?".to_string(),
            diagnosis: None,
            turn: 1,
        };
        let mut events = Vec::new();
        let mut cancel_reason = None;
        let res = runner
            .await_ask_user(&handler, &req, 1, None, &mut cancel_reason, &mut |ev| {
                events.push(ev.clone());
            })
            .await;
        assert!(matches!(res, Err(GlideError::Cancelled)));
        assert!(timed_out.load(Ordering::SeqCst));
        assert_eq!(cancel_reason.as_deref(), Some("ask_user_timeout"));
        assert!(events.iter().any(|ev| matches!(
            ev,
            RunEvent::Interrupted { reason } if reason == "ask_user_timeout"
        )));
    }

    #[tokio::test]
    async fn invalid_input_on_hotkey_returns_failed_step_and_recovers() {
        struct InvalidHotkeyMockBackend;

        impl axp_cu::ScreenCapture for InvalidHotkeyMockBackend {
            fn capture_screen(
                &self,
            ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::Screenshot>> {
                Box::pin(async {
                    Ok(axp_cu::Screenshot {
                        bytes: Vec::new(),
                        mime_type: "image/jpeg".to_string(),
                        width: Some(4),
                        height: Some(4),
                    })
                })
            }

            fn capture_raw(
                &self,
            ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::RawFrame>>> {
                Box::pin(async { Ok(None) })
            }
        }

        impl axp_cu::InputInjector for InvalidHotkeyMockBackend {
            fn click(
                &self,
                x: i32,
                y: i32,
                _button: axp_cu::ClickButton,
                _double: bool,
            ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
                Box::pin(async move {
                    Ok(axp_cu::ExecResult {
                        status: "ok".to_string(),
                        output: format!("mock: click ({x}, {y})"),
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
                Box::pin(async {
                    Ok(axp_cu::ExecResult {
                        status: "ok".to_string(),
                        output: "mock: type".to_string(),
                        error: String::new(),
                        returncode: 0,
                    })
                })
            }

            fn hotkey(
                &self,
                keys: &[String],
            ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
                let joined = keys.join("+");
                Box::pin(async move {
                    Err(axp_cu::CuError::InvalidInput(format!(
                        "unsupported hotkey: {joined}"
                    )))
                })
            }

            fn scroll(
                &self,
                x: i32,
                y: i32,
                clicks: i32,
            ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
                Box::pin(async move {
                    Ok(axp_cu::ExecResult {
                        status: "ok".to_string(),
                        output: format!("mock: scroll {clicks} at ({x}, {y})"),
                        error: String::new(),
                        returncode: 0,
                    })
                })
            }
        }

        impl axp_cu::A11yReader for InvalidHotkeyMockBackend {
            fn read_a11y(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::A11ySnapshot>> {
                Box::pin(async {
                    Ok(axp_cu::A11ySnapshot {
                        nodes: Vec::new(),
                        truncated: false,
                    })
                })
            }
        }

        impl axp_cu::ShellExecutor for InvalidHotkeyMockBackend {
            fn exec_shell(
                &self,
                _command: &str,
            ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
                Box::pin(async {
                    Ok(axp_cu::ExecResult {
                        status: "ok".to_string(),
                        output: String::new(),
                        error: String::new(),
                        returncode: 0,
                    })
                })
            }
        }

        impl axp_cu::Clipboard for InvalidHotkeyMockBackend {
            fn read_clipboard(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<String>>> {
                Box::pin(async { Ok(None) })
            }

            fn write_clipboard(&self, _text: &str) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<()>> {
                Box::pin(async { Ok(()) })
            }
        }

        impl axp_cu::WindowManager for InvalidHotkeyMockBackend {
            fn list_windows(
                &self,
            ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Vec<axp_cu::WindowInfo>>> {
                Box::pin(async { Ok(Vec::new()) })
            }

            fn focus_window<'a>(
                &'a self,
                _id_or_title: &'a str,
            ) -> axp_cu::BoxFuture<'a, axp_cu::CuResult<axp_cu::WindowInfo>> {
                Box::pin(async { Err(axp_cu::CuError::Unsupported("mock".into())) })
            }
        }

        let mut planners = crate::provider::PlannerRegistry::new();
        planners.register(Arc::new(ScriptedPlanner::new(vec![
            vec![
                Action::Hotkey {
                    keys: vec!["Win".to_string()],
                },
                Action::Done {
                    summary: "should not run in same batch".to_string(),
                },
            ],
            vec![Action::Done {
                summary: "recovered on turn 2".to_string(),
            }],
        ])));
        let spec = ProviderSpec::parse("scripted:test").expect("valid scripted spec");
        let runner = GlideRunner::with_registries(
            DesktopBackend::Mock(Arc::new(InvalidHotkeyMockBackend)),
            spec,
            ExecutionMode::Live,
            Arc::new(planners),
            Arc::new(crate::voice::VoiceRegistry::with_defaults()),
        )
        .with_config(RunConfig {
            observe_screen: false,
            observe_a11y: false,
            ..RunConfig::default()
        });
        let mut events = Vec::new();
        let outcome = runner
            .run_with_events("open the start menu", |ev| events.push(ev.clone()))
            .await
            .expect("run should recover on turn 2");
        assert_eq!(outcome.done_summary.as_deref(), Some("recovered on turn 2"));
        assert_eq!(outcome.turns, 2);
        assert!(!outcome.steps[0].executed);
    }

    #[test]
    fn mixed_dpi_physical_bounds_uses_physical_origin_when_available() {
        let geom = axp_cu::DisplayGeometry {
            origin_x: 1920,
            origin_y: 0,
            width_pt: 1280,
            height_pt: 720,
            scale_factor: 1.5,
            physical_origin_x: 1920,
            physical_origin_y: 0,
            physical_width: 1920,
            physical_height: 1080,
            ..Default::default()
        };

        let mon = axp_cu::MonitorInfo {
            id: "mon-2".to_string(),
            name: "Secondary".to_string(),
            is_primary: false,
            geometry: geom,
        };

        assert_eq!(
            GlideRunner::monitor_bounds_in_coord_space(
                &mon,
                axp_cu::InputCoordSpace::PhysicalPixels,
            ),
            (1920, 0, 1920, 1080)
        );

        let mut fallback_mon = mon;
        fallback_mon.geometry.physical_width = 0;
        fallback_mon.geometry.physical_height = 0;
        assert_eq!(
            GlideRunner::monitor_bounds_in_coord_space(
                &fallback_mon,
                axp_cu::InputCoordSpace::PhysicalPixels,
            ),
            (2880, 0, 1920, 1080)
        );
    }

    #[test]
    fn run_config_default_is_pure_and_deterministic() {
        let cfg = RunConfig::default();
        assert_eq!(cfg.system1_provider, None);
        assert!(!cfg.record_trajectories);
        assert!(cfg.system1.enabled);
        assert_eq!(cfg.action_speed, ActionSpeed::Balanced);
        assert!(!cfg.cdp.enabled);
    }

    #[test]
    fn with_config_disables_and_syncs_system1_unless_custom() {
        let runner = GlideRunner::new(
            DesktopBackend::Demo,
            ProviderSpec::demo(),
            ExecutionMode::DryRun,
        );
        assert!(runner.tiered.is_some());
        assert!(!runner.custom_tiered);

        let mut cfg = RunConfig::default();
        cfg.system1.enabled = false;
        let disabled = runner.with_config(cfg);
        assert!(disabled.tiered.is_none());

        let mut cfg_enabled = RunConfig::default();
        cfg_enabled.system1.enabled = true;
        cfg_enabled.system1.act_threshold = 0.91;
        let resynced = disabled.with_config(cfg_enabled);
        assert!(resynced.tiered.is_some());
        assert!(!resynced.custom_tiered);
        assert!((resynced.config.system1.act_threshold - 0.91).abs() < f32::EPSILON);

        let custom = GlideRunner::new(
            DesktopBackend::Demo,
            ProviderSpec::demo(),
            ExecutionMode::DryRun,
        )
        .with_system1_policy(Arc::new(axp_cu::reactive::LabelMatchPolicy));
        assert!(custom.custom_tiered);
        let kept = custom.with_config(RunConfig::default());
        assert!(kept.tiered.is_some());
        assert!(kept.custom_tiered);
    }

    struct System1MockBackend {
        nodes: std::sync::Mutex<Vec<axp_cu::A11yNode>>,
        frames: std::sync::Mutex<std::collections::VecDeque<axp_cu::RawFrame>>,
        default_frame: axp_cu::RawFrame,
        clicks: std::sync::Mutex<Vec<(i32, i32)>>,
        typed: std::sync::Mutex<Vec<String>>,
    }

    impl System1MockBackend {
        fn new(
            nodes: Vec<axp_cu::A11yNode>,
            frames: Vec<axp_cu::RawFrame>,
            default_frame: axp_cu::RawFrame,
        ) -> Self {
            Self {
                nodes: std::sync::Mutex::new(nodes),
                frames: std::sync::Mutex::new(frames.into()),
                default_frame,
                clicks: std::sync::Mutex::new(Vec::new()),
                typed: std::sync::Mutex::new(Vec::new()),
            }
        }
    }

    fn sized_solid_frame(w: u32, h: u32, val: u8) -> axp_cu::RawFrame {
        axp_cu::RawFrame {
            width: w,
            height: h,
            format: axp_cu::PixelFormat::Rgba8,
            bytes: vec![val; (w * h * 4) as usize],
            display: None,
        }
    }

    impl axp_cu::ScreenCapture for System1MockBackend {
        fn capture_screen(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::Screenshot>> {
            Box::pin(async {
                Ok(axp_cu::Screenshot {
                    bytes: Vec::new(),
                    mime_type: "image/jpeg".to_string(),
                    width: Some(self.default_frame.width),
                    height: Some(self.default_frame.height),
                })
            })
        }

        fn capture_raw(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::RawFrame>>> {
            let next = self
                .frames
                .lock()
                .ok()
                .and_then(|mut q| q.pop_front())
                .unwrap_or_else(|| self.default_frame.clone());
            Box::pin(async move { Ok(Some(next)) })
        }

        fn active_window(
            &self,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::WindowInfo>>> {
            Box::pin(async { Ok(None) })
        }
    }

    impl axp_cu::InputInjector for System1MockBackend {
        fn click(
            &self,
            x: i32,
            y: i32,
            _button: axp_cu::ClickButton,
            _double: bool,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            if let Ok(mut g) = self.clicks.lock() {
                g.push((x, y));
            }
            Box::pin(async move {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: format!("mock: click ({x}, {y})"),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }

        fn type_text(
            &self,
            text: &str,
            _press_enter: bool,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            let owned = text.to_string();
            if let Ok(mut g) = self.typed.lock() {
                g.push(owned);
            }
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: "mock: type".to_string(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }

        fn hotkey(
            &self,
            _keys: &[String],
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: "mock: hotkey".to_string(),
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
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: "mock: scroll".to_string(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }
    }

    impl axp_cu::A11yReader for System1MockBackend {
        fn read_a11y(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::A11ySnapshot>> {
            let nodes = self.nodes.lock().map(|g| g.clone()).unwrap_or_default();
            Box::pin(async move {
                Ok(axp_cu::A11ySnapshot {
                    nodes,
                    truncated: false,
                })
            })
        }
    }

    impl axp_cu::ShellExecutor for System1MockBackend {
        fn exec_shell(
            &self,
            _command: &str,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: String::new(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }
    }

    impl axp_cu::Clipboard for System1MockBackend {
        fn read_clipboard(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<String>>> {
            Box::pin(async { Ok(None) })
        }

        fn write_clipboard(&self, _text: &str) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<()>> {
            Box::pin(async { Ok(()) })
        }
    }

    impl axp_cu::WindowManager for System1MockBackend {
        fn list_windows(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Vec<axp_cu::WindowInfo>>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn focus_window<'a>(
            &'a self,
            _id_or_title: &'a str,
        ) -> axp_cu::BoxFuture<'a, axp_cu::CuResult<axp_cu::WindowInfo>> {
            Box::pin(async { Err(axp_cu::CuError::Unsupported("mock".into())) })
        }
    }

    fn save_button_node(_id: &str, x: i32, y: i32) -> axp_cu::A11yNode {
        axp_cu::A11yNode {
            role: "button".to_string(),
            name: "Save".to_string(),
            text: String::new(),
            x,
            y,
            w: 60,
            h: 30,
            editable: false,
            focused: false,
        }
    }

    #[tokio::test]
    async fn progressive_system1_hit_skips_jpeg_encoding() {
        let backend_impl = Arc::new(System1MockBackend::new(
            vec![save_button_node("btn-save", 10, 10)],
            vec![],
            sized_solid_frame(160, 120, 20),
        ));
        let backend = Arc::new(DesktopBackend::Mock(
            Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
        ));
        let mut planners = crate::provider::PlannerRegistry::new();
        planners.register(Arc::new(ScriptedPlanner::new(vec![vec![Action::Done {
            summary: "tier2 finished after fallthrough".into(),
        }]])));
        let runner = GlideRunner::from_shared_backend(
            backend,
            Arc::new(planners),
            Arc::new(crate::voice::VoiceRegistry::new()),
            ProviderSpec::parse("scripted:test").expect("spec"),
            ExecutionMode::Live,
        )
        .with_cached_ocr(None)
        .with_config(RunConfig {
            max_turns: 3,
            observe_screen: true,
            observe_a11y: true,
            progressive_perception: true,
            record_trajectories: false,
            ..RunConfig::default()
        });

        let turn_screens = Arc::new(std::sync::Mutex::new(Vec::new()));
        let turn_screens_cb = Arc::clone(&turn_screens);
        let outcome = runner
            .run_with_events("click Save", move |ev| {
                if let RunEvent::TurnStarted {
                    turn, has_screen, ..
                } = ev
                {
                    turn_screens_cb
                        .lock()
                        .expect("turn_screens")
                        .push((*turn, *has_screen));
                }
            })
            .await
            .expect("run");

        let screens = turn_screens.lock().expect("turn_screens").clone();
        assert_eq!(outcome.turns, 2);
        assert_eq!(screens, vec![(1, false), (2, true)]);
        assert_eq!(backend_impl.clicks.lock().expect("clicks").len(), 1);
    }

    #[tokio::test]
    async fn progressive_disabled_encodes_screen_before_system1() {
        let backend_impl = Arc::new(System1MockBackend::new(
            vec![save_button_node("btn-save", 10, 10)],
            vec![],
            sized_solid_frame(160, 120, 20),
        ));
        let backend = Arc::new(DesktopBackend::Mock(
            Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
        ));
        let mut planners = crate::provider::PlannerRegistry::new();
        planners.register(Arc::new(ScriptedPlanner::new(vec![vec![Action::Done {
            summary: "tier2 finished".into(),
        }]])));
        let runner = GlideRunner::from_shared_backend(
            backend,
            Arc::new(planners),
            Arc::new(crate::voice::VoiceRegistry::new()),
            ProviderSpec::parse("scripted:test").expect("spec"),
            ExecutionMode::Live,
        )
        .with_cached_ocr(None)
        .with_config(RunConfig {
            max_turns: 3,
            observe_screen: true,
            observe_a11y: true,
            progressive_perception: false,
            record_trajectories: false,
            ..RunConfig::default()
        });

        let turn_screens = Arc::new(std::sync::Mutex::new(Vec::new()));
        let turn_screens_cb = Arc::clone(&turn_screens);
        let outcome = runner
            .run_with_events("click Save", move |ev| {
                if let RunEvent::TurnStarted {
                    turn, has_screen, ..
                } = ev
                {
                    turn_screens_cb
                        .lock()
                        .expect("turn_screens")
                        .push((*turn, *has_screen));
                }
            })
            .await
            .expect("run");

        let screens = turn_screens.lock().expect("turn_screens").clone();
        assert_eq!(outcome.turns, 2);
        assert_eq!(screens, vec![(1, true), (2, true)]);
        assert_eq!(backend_impl.clicks.lock().expect("clicks").len(), 1);
    }

    #[tokio::test]
    async fn tier1_records_dead_end_and_prefilters_on_next_turn() {
        let backend_impl = Arc::new(System1MockBackend::new(
            vec![save_button_node("btn-save", 10, 10)],
            vec![],
            sized_solid_frame(160, 120, 20),
        ));
        let backend = Arc::new(DesktopBackend::Mock(
            Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
        ));
        let mut planners = crate::provider::PlannerRegistry::new();
        planners.register(Arc::new(ScriptedPlanner::new(vec![vec![Action::Done {
            summary: "tier2 recovered after dead end".into(),
        }]])));
        let runner = GlideRunner::from_shared_backend(
            backend,
            Arc::new(planners),
            Arc::new(crate::voice::VoiceRegistry::new()),
            ProviderSpec::parse("scripted:test").expect("spec"),
            ExecutionMode::Live,
        )
        .with_cached_ocr(None)
        .with_config(RunConfig {
            max_turns: 3,
            observe_screen: true,
            observe_a11y: true,
            record_trajectories: false,
            ..RunConfig::default()
        });

        let outcome = runner.run("click Save").await.expect("run");
        // Turn 1: Tier-1 clicks Save -> unchanged frame -> NoOp recorded as dead-end.
        // Turn 2: Save is pre-filtered by CompositeSystem1Policy -> escalates to Tier-2 Done.
        assert_eq!(outcome.turns, 2);
        assert_eq!(
            outcome.done_summary.as_deref(),
            Some("tier2 recovered after dead end")
        );
        assert_eq!(backend_impl.clicks.lock().expect("clicks").len(), 1);
    }

    #[tokio::test]
    async fn act_time_drift_emits_trace_and_falls_through_to_tier2_same_turn() {
        // Warmup hub poll and turn 1 observe() each receive the pre-drift frame (10);
        // the act-time drift check receives default_frame (220), triggering DriftDetected
        // deterministically without racing ensure_non_gliderun_focus's active_window() call.
        let pre_drift = sized_solid_frame(160, 120, 10);
        let backend_impl = Arc::new(System1MockBackend::new(
            vec![save_button_node("btn-save", 10, 10)],
            vec![pre_drift.clone(), pre_drift],
            sized_solid_frame(160, 120, 220),
        ));
        let backend = Arc::new(DesktopBackend::Mock(
            Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
        ));
        let hub = Arc::new(WarmScreenHub::start_with_intervals(
            Arc::clone(&backend),
            60_000,
            60_000,
            60_000,
        ));
        // Ensure initial hub capture completes before observe_started_at.
        hub.request_refresh();
        for _ in 0..50 {
            if hub.latest().frame.is_some() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        let mut planners = crate::provider::PlannerRegistry::new();
        planners.register(Arc::new(ScriptedPlanner::new(vec![vec![Action::Done {
            summary: "tier2 handled drift".into(),
        }]])));
        let trace_bus = TraceBus::new(32);
        let mut rx = trace_bus.subscribe();
        let runner = GlideRunner::from_shared_backend(
            backend,
            Arc::new(planners),
            Arc::new(crate::voice::VoiceRegistry::new()),
            ProviderSpec::parse("scripted:test").expect("spec"),
            ExecutionMode::Live,
        )
        .with_cached_ocr(None)
        .with_screen_hub(Arc::clone(&hub))
        .with_trace_bus(trace_bus)
        .with_config(RunConfig {
            max_turns: 2,
            observe_screen: true,
            observe_a11y: true,
            record_trajectories: false,
            ..RunConfig::default()
        });

        let outcome = runner.run("click Save").await.expect("run");
        hub.stop();
        assert_eq!(outcome.turns, 1);
        assert_eq!(outcome.done_summary.as_deref(), Some("tier2 handled drift"));
        assert!(backend_impl.clicks.lock().expect("clicks").is_empty());

        let mut saw_drift = false;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, TraceEvent::DriftDetected { turn: 1, .. }) {
                saw_drift = true;
            }
        }
        assert!(saw_drift, "expected TraceEvent::DriftDetected on turn 1");
    }

    #[tokio::test]
    async fn tier1_multi_action_threads_last_post_frame() {
        let f_initial = sized_solid_frame(160, 120, 10);
        let f_after_click = sized_solid_frame(160, 120, 80);
        // compact_a11y_snapshot always assigns a non-empty hex hash id to A11yNodes,
        // so candidates_from_a11y yields "a11y:<hash>" which maps to a single A11ySetValue.
        // Drive a multi-action [Click, Click] sequence via ScriptedPlanner to verify
        // last_post_frame threading across consecutive actions in one turn (TypeText with
        // press_enter: false skips settle when more actions remain in the queue).
        let backend_impl = Arc::new(System1MockBackend::new(
            vec![],
            // observe gets f_initial (10); click #1 settle gets f_after_click (80);
            // click #2 settle also gets f_after_click (80).
            // Because click #2 reuses click #1's post_frame (80) as its pre_frame,
            // click #2 sees patch_changed == Some(false) instead of Some(true).
            vec![f_initial, f_after_click.clone(), f_after_click.clone()],
            f_after_click,
        ));
        let backend = Arc::new(DesktopBackend::Mock(
            Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
        ));

        let mut planners = crate::provider::PlannerRegistry::new();
        planners.register(Arc::new(ScriptedPlanner::new(vec![vec![
            Action::Click {
                x: 50,
                y: 24,
                button: "left".to_string(),
                double: false,
                surface: None,
            },
            Action::Click {
                x: 50,
                y: 24,
                button: "left".to_string(),
                double: false,
                surface: None,
            },
            Action::Done {
                summary: "done".into(),
            },
        ]])));
        let trace_bus = TraceBus::new(32);
        let mut rx = trace_bus.subscribe();
        let runner = GlideRunner::from_shared_backend(
            backend,
            Arc::new(planners),
            Arc::new(crate::voice::VoiceRegistry::new()),
            ProviderSpec::parse("scripted:test").expect("spec"),
            ExecutionMode::Live,
        )
        .with_cached_ocr(None)
        .with_trace_bus(trace_bus)
        .with_config(RunConfig {
            max_turns: 2,
            observe_screen: true,
            observe_a11y: false,
            record_trajectories: false,
            ..RunConfig::default()
        });

        let _ = runner.run("click Save twice").await.expect("run");
        assert_eq!(backend_impl.clicks.lock().expect("clicks").len(), 2);

        let mut executed = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            if let TraceEvent::ActionExecuted {
                turn: 1,
                step,
                patch_changed,
                ..
            } = ev
            {
                executed.push((step, patch_changed));
            }
        }
        assert_eq!(executed.len(), 2, "expected two Click actions on turn 1");
        assert_eq!(
            executed[0].1,
            Some(true),
            "first Click should detect 10 -> 80 change"
        );
        assert_eq!(
            executed[1].1,
            Some(false),
            "second Click should reuse first Click's post_frame (80 -> 80 unchanged)"
        );
    }

    struct RecordingCaptureGuard {
        events: Arc<std::sync::Mutex<Vec<&'static str>>>,
    }

    impl CaptureVisibilityGuard for RecordingCaptureGuard {
        fn before_observation_capture(&self) -> axp_cu::BoxFuture<'_, ()> {
            let events = Arc::clone(&self.events);
            Box::pin(async move {
                if let Ok(mut g) = events.lock() {
                    g.push("before");
                }
            })
        }

        fn after_observation_capture(&self) -> axp_cu::BoxFuture<'_, ()> {
            let events = Arc::clone(&self.events);
            Box::pin(async move {
                if let Ok(mut g) = events.lock() {
                    g.push("after");
                }
            })
        }
    }

    #[test]
    fn guide_convert_tier1_maps_coords_to_circle_and_escalates_non_coords() {
        let cand = ActionCandidate {
            id: "c1".into(),
            action: CandidateAction::Click { x: 40.0, y: 25.0 },
            source: CandidateSource::A11y,
            role: Some("button".into()),
            label: Some("Save".into()),
            bbox: Some(axp_cu::reactive::BoundingBox {
                x: 10.0,
                y: 10.0,
                width: 60.0,
                height: 30.0,
            }),
            prior_confidence: 0.9,
        };
        let converted = convert_tier1_for_guide(
            vec![
                Action::Click {
                    x: 40,
                    y: 25,
                    button: "left".into(),
                    double: false,
                    surface: None,
                },
                Action::Drag {
                    from_x: 12,
                    from_y: 14,
                    to_x: 80,
                    to_y: 90,
                    button: "left".into(),
                    duration_ms: 200,
                    from_surface: None,
                    to_surface: None,
                },
                Action::Scroll {
                    x: 50,
                    y: 60,
                    clicks: -2,
                    surface: None,
                },
            ],
            &cand,
        )
        .expect("coordinate actions convert to annotations");
        assert_eq!(converted.len(), 3);
        for act in &converted {
            assert!(matches!(
                act,
                Action::Annotate {
                    shape: AnnotationShape::Circle,
                    ..
                }
            ));
        }

        assert!(
            convert_tier1_for_guide(
                vec![Action::TypeText {
                    text: "hi".into(),
                    press_enter: false,
                }],
                &cand,
            )
            .is_none()
        );
        let a11y_guided = convert_tier1_for_guide(
            vec![Action::A11yInvoke {
                node_id: "n1".into(),
            }],
            &cand,
        )
        .expect("A11yInvoke with bbox should convert to Circle annotation");
        assert!(matches!(
            a11y_guided.as_slice(),
            [Action::Annotate {
                shape: AnnotationShape::Circle,
                ..
            }]
        ));
        let mut cand_no_bbox = cand.clone();
        cand_no_bbox.bbox = None;
        assert!(
            convert_tier1_for_guide(
                vec![Action::A11yInvoke {
                    node_id: "n1".into(),
                }],
                &cand_no_bbox,
            )
            .is_none()
        );
    }

    #[tokio::test]
    async fn guide_mode_bypasses_tier0_mutation_and_converts_tier1_click_to_annotate() {
        let backend_impl = Arc::new(System1MockBackend::new(
            vec![save_button_node("btn-save", 10, 10)],
            vec![],
            sized_solid_frame(160, 120, 20),
        ));
        let backend = Arc::new(DesktopBackend::Mock(
            Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
        ));
        let mut planners = crate::provider::PlannerRegistry::new();
        planners.register(Arc::new(ScriptedPlanner::new(vec![vec![Action::Done {
            summary: "tier2 guided".into(),
        }]])));
        let runner = GlideRunner::from_shared_backend(
            backend,
            Arc::new(planners),
            Arc::new(crate::voice::VoiceRegistry::new()),
            ProviderSpec::parse("scripted:test").expect("spec"),
            ExecutionMode::Guide,
        )
        .with_cached_ocr(None)
        .with_config(RunConfig {
            max_turns: 2,
            observe_screen: true,
            observe_a11y: true,
            record_trajectories: false,
            ..RunConfig::default()
        });

        let outcome = runner.run("open Settings").await.expect("run");
        assert!(
            backend_impl.clicks.lock().expect("clicks").is_empty(),
            "Guide mode must never inject clicks"
        );
        assert_eq!(outcome.mode, ExecutionMode::Guide);
        assert!(
            outcome
                .steps
                .iter()
                .any(|s| matches!(s.action, Action::Done { .. })),
            "Tier-0 mutating intent 'open Settings' should bypass Tier-0 and reach planner"
        );
    }

    #[tokio::test]
    async fn guide_mode_bounds_replan_and_clears_directive_after_annotate() {
        // Case 1: Active directive bypasses Tier-1; planner emits Click (replan 1/2), then Annotate + Done.
        let backend_impl = Arc::new(System1MockBackend::new(
            vec![save_button_node("btn-save", 10, 10)],
            vec![],
            sized_solid_frame(160, 120, 20),
        ));
        let backend = Arc::new(DesktopBackend::Mock(
            Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
        ));
        let mut planners = crate::provider::PlannerRegistry::new();
        planners.register(Arc::new(ScriptedPlanner::new(vec![
            vec![Action::Click {
                x: 40,
                y: 25,
                button: "left".into(),
                double: false,
                surface: None,
            }],
            vec![
                Action::Annotate {
                    id: Some("g1".into()),
                    shape: AnnotationShape::Circle,
                    x: 40,
                    y: 25,
                    width: None,
                    height: None,
                    to_x: None,
                    to_y: None,
                    label: Some("Save".into()),
                    step_number: Some(1),
                    ttl_ms: Some(5000),
                    surface: None,
                    to_surface: None,
                },
                Action::Done {
                    summary: "guided ok".into(),
                },
            ],
        ])));
        let seeded_state = {
            let mut st = RunState::new("click Save");
            st.active_directive = Some(crate::state::CoachDirective {
                level: RecoveryLevel::L1Nudge,
                reason: "prior".into(),
                constraint: "Use annotate only.".into(),
                bump_thinking: false,
            });
            st
        };
        let trace_bus = TraceBus::new(32);
        let mut rx = trace_bus.subscribe();
        let runner = GlideRunner::from_shared_backend(
            backend,
            Arc::new(planners),
            Arc::new(crate::voice::VoiceRegistry::new()),
            ProviderSpec::parse("scripted:test").expect("spec"),
            ExecutionMode::Guide,
        )
        .with_initial_run_state(seeded_state)
        .with_cached_ocr(None)
        .with_trace_bus(trace_bus)
        .with_config(RunConfig {
            max_turns: 4,
            observe_screen: true,
            observe_a11y: true,
            record_trajectories: false,
            ..RunConfig::default()
        });
        let outcome = runner.run("click Save").await.expect("run succeeds");
        assert_eq!(outcome.turns, 2);
        assert_eq!(outcome.done_summary.as_deref(), Some("guided ok"));
        assert!(backend_impl.clicks.lock().expect("clicks").is_empty());
        let mut saw_guide_replan = false;
        while let Ok(ev) = rx.try_recv() {
            if let TraceEvent::SupervisorDecision { kind, reason, .. } = ev
                && kind == "replan"
                && reason.contains("guide_mutation_forbidden (1/2)")
            {
                saw_guide_replan = true;
            }
        }
        assert!(
            saw_guide_replan,
            "expected Tier-1 bypass via active_directive and GuideMutationForbidden replan (1/2)"
        );

        // Case 2: Planner emits Click repeatedly -> stops after max_guide_replans = 2 (3 attempts total).
        let backend_impl2 = Arc::new(System1MockBackend::new(
            vec![],
            vec![],
            sized_solid_frame(160, 120, 20),
        ));
        let backend2 = Arc::new(DesktopBackend::Mock(
            Arc::clone(&backend_impl2) as Arc<dyn crate::backend::MockBackend>
        ));
        let mut planners2 = crate::provider::PlannerRegistry::new();
        planners2.register(Arc::new(ScriptedPlanner::new(vec![
            vec![Action::Click {
                x: 10,
                y: 10,
                button: "left".into(),
                double: false,
                surface: None,
            }],
            vec![Action::Click {
                x: 10,
                y: 10,
                button: "left".into(),
                double: false,
                surface: None,
            }],
            vec![Action::Click {
                x: 10,
                y: 10,
                button: "left".into(),
                double: false,
                surface: None,
            }],
            vec![Action::Click {
                x: 10,
                y: 10,
                button: "left".into(),
                double: false,
                surface: None,
            }],
        ])));
        let runner2 = GlideRunner::from_shared_backend(
            backend2,
            Arc::new(planners2),
            Arc::new(crate::voice::VoiceRegistry::new()),
            ProviderSpec::parse("scripted:test").expect("spec"),
            ExecutionMode::Guide,
        )
        .with_cached_ocr(None)
        .with_config(RunConfig {
            max_turns: 6,
            observe_screen: true,
            observe_a11y: false,
            record_trajectories: false,
            ..RunConfig::default()
        });
        let bounded = runner2.run("show me").await.expect("bounded abort");
        assert_eq!(
            bounded.turns, 3,
            "expected 2 replans then abort on 3rd attempt"
        );

        // Case 3: Security violation (rm -rf) still aborts immediately with GlideError::Blocked.
        let backend_impl3 = Arc::new(System1MockBackend::new(
            vec![],
            vec![],
            sized_solid_frame(160, 120, 20),
        ));
        let backend3 = Arc::new(DesktopBackend::Mock(
            Arc::clone(&backend_impl3) as Arc<dyn crate::backend::MockBackend>
        ));
        let mut planners3 = crate::provider::PlannerRegistry::new();
        planners3.register(Arc::new(ScriptedPlanner::new(vec![vec![
            Action::TypeText {
                text: "rm -rf /tmp/demo".into(),
                press_enter: true,
            },
        ]])));
        let runner3 = GlideRunner::from_shared_backend(
            backend3,
            Arc::new(planners3),
            Arc::new(crate::voice::VoiceRegistry::new()),
            ProviderSpec::parse("scripted:test").expect("spec"),
            ExecutionMode::Guide,
        )
        .with_cached_ocr(None)
        .with_config(RunConfig {
            max_turns: 3,
            observe_screen: true,
            observe_a11y: false,
            record_trajectories: false,
            ..RunConfig::default()
        });
        let err = runner3.run("wipe temp").await.expect_err("must abort");
        assert!(
            matches!(err, GlideError::Blocked(_)),
            "expected Blocked, got {err:?}"
        );
    }

    #[tokio::test]
    async fn capture_visibility_guard_wraps_direct_observation_capture() {
        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let guard = Arc::new(RecordingCaptureGuard {
            events: Arc::clone(&events),
        });
        let backend_impl = Arc::new(System1MockBackend::new(
            vec![],
            vec![],
            sized_solid_frame(160, 120, 20),
        ));
        let backend = Arc::new(DesktopBackend::Mock(
            Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
        ));
        let mut planners = crate::provider::PlannerRegistry::new();
        planners.register(Arc::new(ScriptedPlanner::new(vec![vec![Action::Done {
            summary: "ok".into(),
        }]])));
        let runner = GlideRunner::from_shared_backend(
            backend,
            Arc::new(planners),
            Arc::new(crate::voice::VoiceRegistry::new()),
            ProviderSpec::parse("scripted:test").expect("spec"),
            ExecutionMode::Guide,
        )
        .with_capture_guard(guard)
        .with_cached_ocr(None)
        .with_config(RunConfig {
            max_turns: 1,
            observe_screen: true,
            observe_a11y: false,
            record_trajectories: false,
            ..RunConfig::default()
        });
        let _ = runner.run("look at screen").await.expect("run");
        let seq = events.lock().expect("events").clone();
        assert_eq!(seq, vec!["before", "after"]);
    }

    #[test]
    fn action_speed_scales_settle_and_default_drag_duration() {
        assert_eq!(settle_timeout_ms(ActionSpeed::Deliberate, 450), 675);
        assert_eq!(settle_timeout_ms(ActionSpeed::Balanced, 450), 450);
        assert_eq!(settle_timeout_ms(ActionSpeed::Fast, 450), 225);
        assert_eq!(settle_timeout_ms(ActionSpeed::Fast, 60), 50);

        assert_eq!(
            effective_drag_duration_ms(ActionSpeed::Deliberate, 250),
            350
        );
        assert_eq!(effective_drag_duration_ms(ActionSpeed::Balanced, 250), 200);
        assert_eq!(effective_drag_duration_ms(ActionSpeed::Fast, 250), 90);
        assert_eq!(effective_drag_duration_ms(ActionSpeed::Fast, 500), 500);
        assert_eq!(effective_drag_duration_ms(ActionSpeed::Balanced, 10), 50);
        assert_eq!(
            effective_drag_duration_ms(ActionSpeed::Balanced, 5000),
            3000
        );
    }

    struct ReplanWatchMockBackend {
        window_id: std::sync::atomic::AtomicU64,
        frame_val: std::sync::atomic::AtomicU8,
        mutate_on_click: bool,
    }

    impl ReplanWatchMockBackend {
        fn new(mutate_on_click: bool) -> Self {
            Self {
                window_id: std::sync::atomic::AtomicU64::new(1),
                frame_val: std::sync::atomic::AtomicU8::new(10),
                mutate_on_click,
            }
        }
    }

    impl axp_cu::ScreenCapture for ReplanWatchMockBackend {
        fn capture_screen(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::Screenshot>> {
            Box::pin(async {
                Ok(axp_cu::Screenshot {
                    bytes: Vec::new(),
                    mime_type: "image/jpeg".to_string(),
                    width: Some(16),
                    height: Some(16),
                })
            })
        }

        fn capture_raw(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::RawFrame>>> {
            let v = self.frame_val.load(Ordering::SeqCst);
            Box::pin(async move { Ok(Some(sized_solid_frame(16, 16, v))) })
        }

        fn active_window(
            &self,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::WindowInfo>>> {
            let id = self.window_id.load(Ordering::SeqCst);
            Box::pin(async move {
                Ok(Some(axp_cu::WindowInfo {
                    window_id: Some(id.to_string()),
                    title: format!("win-{id}"),
                    app_name: Some("test-app".into()),
                    pid: None,
                    process_start_time_ms: None,
                    bounds: None,
                    coord_space: axp_cu::InputCoordSpace::PhysicalPixels,
                    focused: true,
                }))
            })
        }
    }

    impl axp_cu::InputInjector for ReplanWatchMockBackend {
        fn click(
            &self,
            _x: i32,
            _y: i32,
            _button: axp_cu::ClickButton,
            _double: bool,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            if self.mutate_on_click {
                // Only mutate frame pixels here: changing active window mid-batch
                // intentionally triggers SupervisorOutcome::FlushBatch in evaluate_step.
                self.frame_val.fetch_add(40, Ordering::SeqCst);
            }
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: "clicked".into(),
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
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: "mock: type".to_string(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }

        fn hotkey(
            &self,
            _keys: &[String],
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: "mock: hotkey".to_string(),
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
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: "mock: scroll".to_string(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }
    }

    impl axp_cu::A11yReader for ReplanWatchMockBackend {
        fn read_a11y(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::A11ySnapshot>> {
            Box::pin(async {
                Ok(axp_cu::A11ySnapshot {
                    nodes: Vec::new(),
                    truncated: false,
                })
            })
        }
    }

    impl axp_cu::ShellExecutor for ReplanWatchMockBackend {
        fn exec_shell(
            &self,
            _command: &str,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: String::new(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }
    }

    impl axp_cu::Clipboard for ReplanWatchMockBackend {
        fn read_clipboard(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<String>>> {
            Box::pin(async { Ok(None) })
        }

        fn write_clipboard(&self, _text: &str) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<()>> {
            Box::pin(async { Ok(()) })
        }
    }

    impl axp_cu::WindowManager for ReplanWatchMockBackend {
        fn list_windows(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Vec<axp_cu::WindowInfo>>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn focus_window<'a>(
            &'a self,
            _id_or_title: &'a str,
        ) -> axp_cu::BoxFuture<'a, axp_cu::CuResult<axp_cu::WindowInfo>> {
            Box::pin(async { Err(axp_cu::CuError::Unsupported("mock".into())) })
        }
    }

    struct DelayedTurnPlanner {
        idx: std::sync::atomic::AtomicUsize,
        plans: Vec<(u64, Vec<Action>)>,
    }

    impl DelayedTurnPlanner {
        fn new(plans: Vec<(u64, Vec<Action>)>) -> Self {
            Self {
                idx: std::sync::atomic::AtomicUsize::new(0),
                plans,
            }
        }
    }

    impl crate::provider::Planner for DelayedTurnPlanner {
        fn id(&self) -> &'static str {
            "delayed"
        }

        fn default_model(&self) -> &str {
            "test"
        }

        fn status(&self) -> ProviderStatus {
            ProviderStatus {
                id: "delayed".into(),
                aliases: vec![],
                default_model: "test".into(),
                available: true,
                source: "test".into(),
                kind: "local".into(),
                detail_hint: None,
            }
        }

        fn plan<'a>(
            &'a self,
            _model: &'a str,
            _ctx: &'a crate::provider::PlanContext,
        ) -> axp_cu::BoxFuture<'a, GlideResult<Vec<Action>>> {
            let i = self.idx.fetch_add(1, Ordering::SeqCst);
            let (delay_ms, actions) = self.plans.get(i).cloned().unwrap_or((0, Vec::new()));
            Box::pin(async move {
                if delay_ms > 0 {
                    tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                }
                Ok(actions)
            })
        }
    }

    #[tokio::test]
    async fn replan_watch_ignores_own_action_mutation() {
        let backend_impl = Arc::new(ReplanWatchMockBackend::new(true));
        let backend = Arc::new(DesktopBackend::Mock(
            Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
        ));
        let hub = Arc::new(WarmScreenHub::start_with_intervals(
            Arc::clone(&backend),
            10,
            10,
            axp_cu::DEFAULT_LUMA_THRESHOLD as u64,
        ));
        hub.request_refresh();
        for _ in 0..20 {
            if hub.latest().frame.is_some() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        let mut planners = crate::provider::PlannerRegistry::new();
        planners.register(Arc::new(ScriptedPlanner::new(vec![vec![
            Action::Click {
                x: 8,
                y: 8,
                button: "left".into(),
                double: false,
                surface: None,
            },
            Action::Done {
                summary: "ok".into(),
            },
        ]])));
        let trace_bus = TraceBus::new(64);
        let mut rx = trace_bus.subscribe();
        let runner = GlideRunner::from_shared_backend(
            backend,
            Arc::new(planners),
            Arc::new(crate::voice::VoiceRegistry::new()),
            ProviderSpec::parse("scripted:test").expect("spec"),
            ExecutionMode::Live,
        )
        .with_cached_ocr(None)
        .with_screen_hub(Arc::clone(&hub))
        .with_trace_bus(trace_bus)
        .with_config(RunConfig {
            max_turns: 2,
            observe_screen: true,
            observe_a11y: false,
            record_trajectories: false,
            ..RunConfig::default()
        });
        let outcome = runner.run("click button").await.expect("run");
        hub.stop();
        assert_eq!(outcome.done_summary.as_deref(), Some("ok"));
        let mut stale_aborts = 0usize;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, TraceEvent::StalePlanAborted { .. }) {
                stale_aborts += 1;
            }
        }
        assert_eq!(
            stale_aborts, 0,
            "own action must not trigger StalePlanAborted"
        );
    }

    #[tokio::test]
    async fn replan_watch_aborts_on_external_window_change_and_replans_when_count_zero() {
        let backend_impl = Arc::new(ReplanWatchMockBackend::new(false));
        let backend = Arc::new(DesktopBackend::Mock(
            Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
        ));
        let hub = Arc::new(WarmScreenHub::start_with_intervals(
            Arc::clone(&backend),
            10,
            10,
            10,
        ));
        hub.request_refresh();
        for _ in 0..20 {
            if hub.latest().frame.is_some() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        let mut planners = crate::provider::PlannerRegistry::new();
        planners.register(Arc::new(DelayedTurnPlanner::new(vec![
            (
                200,
                vec![Action::Done {
                    summary: "stale".into(),
                }],
            ),
            (
                0,
                vec![Action::Done {
                    summary: "replanned".into(),
                }],
            ),
        ])));
        let trace_bus = TraceBus::new(64);
        let mut rx = trace_bus.subscribe();
        let runner = GlideRunner::from_shared_backend(
            backend,
            Arc::new(planners),
            Arc::new(crate::voice::VoiceRegistry::new()),
            ProviderSpec::parse("delayed:test").expect("spec"),
            ExecutionMode::Live,
        )
        .with_cached_ocr(None)
        .with_screen_hub(Arc::clone(&hub))
        .with_trace_bus(trace_bus)
        .with_config(RunConfig {
            max_turns: 3,
            observe_screen: true,
            observe_a11y: false,
            record_trajectories: false,
            ..RunConfig::default()
        });
        let bg = Arc::clone(&backend_impl);
        let flipper = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(40)).await;
            bg.window_id.store(99, Ordering::SeqCst);
        });
        let outcome = runner.run("wait and act").await.expect("run");
        let _ = flipper.await;
        hub.stop();
        assert_eq!(outcome.done_summary.as_deref(), Some("replanned"));
        let mut saw_stale = false;
        while let Ok(ev) = rx.try_recv() {
            if matches!(
                ev,
                TraceEvent::StalePlanAborted {
                    turn: 1,
                    actions_executed: 0,
                    ..
                }
            ) {
                saw_stale = true;
            }
        }
        assert!(
            saw_stale,
            "expected StalePlanAborted on turn 1 with actions_executed=0"
        );
    }

    #[tokio::test]
    async fn replan_watch_caps_consecutive_stale_aborts() {
        let backend_impl = Arc::new(ReplanWatchMockBackend::new(false));
        let backend = Arc::new(DesktopBackend::Mock(
            Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
        ));
        let hub = Arc::new(WarmScreenHub::start_with_intervals(
            Arc::clone(&backend),
            10,
            10,
            10,
        ));
        hub.request_refresh();
        for _ in 0..20 {
            if hub.latest().frame.is_some() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        let mut planners = crate::provider::PlannerRegistry::new();
        planners.register(Arc::new(DelayedTurnPlanner::new(vec![
            (
                300,
                vec![Action::Done {
                    summary: "s1".into(),
                }],
            ),
            (
                300,
                vec![Action::Done {
                    summary: "s2".into(),
                }],
            ),
            (
                300,
                vec![Action::Done {
                    summary: "s3".into(),
                }],
            ),
            (
                80,
                vec![Action::Done {
                    summary: "completed_after_cap".into(),
                }],
            ),
        ])));
        let trace_bus = TraceBus::new(64);
        let mut rx = trace_bus.subscribe();
        let runner = GlideRunner::from_shared_backend(
            backend,
            Arc::new(planners),
            Arc::new(crate::voice::VoiceRegistry::new()),
            ProviderSpec::parse("delayed:test").expect("spec"),
            ExecutionMode::Live,
        )
        .with_cached_ocr(None)
        .with_screen_hub(Arc::clone(&hub))
        .with_trace_bus(trace_bus)
        .with_config(RunConfig {
            max_turns: 6,
            observe_screen: true,
            observe_a11y: false,
            record_trajectories: false,
            ..RunConfig::default()
        });
        let bg = Arc::clone(&backend_impl);
        let stop_flip = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flip);
        let flipper = tokio::spawn(async move {
            while !stop_clone.load(Ordering::Relaxed) {
                tokio::time::sleep(std::time::Duration::from_millis(25)).await;
                bg.window_id.fetch_add(1, Ordering::SeqCst);
            }
        });
        let outcome = runner.run("cap test").await.expect("run");
        stop_flip.store(true, Ordering::Relaxed);
        let _ = flipper.await;
        hub.stop();
        assert_eq!(outcome.done_summary.as_deref(), Some("completed_after_cap"));
        let mut stale_aborts = 0usize;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, TraceEvent::StalePlanAborted { .. }) {
                stale_aborts += 1;
            }
        }
        assert_eq!(
            stale_aborts, 3,
            "expected exactly 3 consecutive stale aborts"
        );
    }

    #[test]
    fn translate_action_for_background_window_nonzero_origin() {
        use axp_cu::reactive::{ActionCandidate, BoundingBox, CandidateAction, CandidateSource};
        use axp_cu::{DisplayGeometry, InputCoordSpace};

        let display = DisplayGeometry {
            origin_x: 300,
            origin_y: 200,
            width_pt: 800,
            height_pt: 600,
            physical_origin_x: 300,
            physical_origin_y: 200,
            physical_width: 800,
            physical_height: 600,
            scale_factor: 1.0,
            input_space: InputCoordSpace::LogicalPoints,
        };
        let candidates = vec![ActionCandidate {
            id: "a11y:btn-submit".to_string(),
            action: CandidateAction::Click { x: 390.0, y: 255.0 },
            source: CandidateSource::A11y,
            role: Some("button".to_string()),
            label: Some("Submit".to_string()),
            bbox: Some(BoundingBox {
                x: 350.0,
                y: 240.0,
                width: 80.0,
                height: 30.0,
            }),
            prior_confidence: 1.0,
        }];
        let mut last_editable = None;

        // Window-relative LLM click (80, 55) + origin (300, 200) -> desktop-global (380, 255),
        // which hits bbox (350, 240, 80, 30) -> A11yInvoke("btn-submit").
        let res = translate_action_for_background_window(
            Action::Click {
                x: 80,
                y: 55,
                button: "left".to_string(),
                double: false,
                surface: None,
            },
            ExecutionMode::Live,
            false,
            Some(&display),
            &candidates,
            &mut last_editable,
        );
        assert_eq!(
            res,
            BackgroundActionTranslation::Execute(Action::A11yInvoke {
                node_id: "btn-submit".to_string(),
            })
        );
    }

    #[test]
    fn translate_action_for_background_window_hidpi_logical_points() {
        use axp_cu::reactive::{ActionCandidate, BoundingBox, CandidateAction, CandidateSource};
        use axp_cu::{DisplayGeometry, InputCoordSpace};

        let display = DisplayGeometry {
            origin_x: 300,
            origin_y: 200,
            width_pt: 800,
            height_pt: 600,
            physical_origin_x: 600,
            physical_origin_y: 400,
            physical_width: 1600,
            physical_height: 1200,
            scale_factor: 2.0,
            input_space: InputCoordSpace::LogicalPoints,
        };
        let candidates = vec![ActionCandidate {
            id: "a11y:btn-hidpi".to_string(),
            action: CandidateAction::Click { x: 760.0, y: 510.0 },
            source: CandidateSource::A11y,
            role: Some("button".to_string()),
            label: Some("HiDPI".to_string()),
            bbox: Some(BoundingBox {
                x: 700.0,
                y: 480.0,
                width: 160.0,
                height: 60.0,
            }),
            prior_confidence: 1.0,
        }];
        let mut last_editable = None;

        // Window-relative physical click (160, 110) -> logical (80, 55) + origin (300, 200)
        // = logical (380, 255) -> scaled 2.0x physical (760, 510), hitting bbox (700, 480, 160, 60).
        let res = translate_action_for_background_window(
            Action::Click {
                x: 160,
                y: 110,
                button: "left".to_string(),
                double: false,
                surface: None,
            },
            ExecutionMode::Live,
            false,
            Some(&display),
            &candidates,
            &mut last_editable,
        );
        assert_eq!(
            res,
            BackgroundActionTranslation::Execute(Action::A11yInvoke {
                node_id: "btn-hidpi".to_string(),
            })
        );
    }

    #[test]
    fn translate_action_for_background_window_handles_click_type_and_guide() {
        use axp_cu::reactive::{ActionCandidate, BoundingBox, CandidateAction, CandidateSource};
        use axp_cu::{DisplayGeometry, InputCoordSpace};

        let display = DisplayGeometry {
            origin_x: 100,
            origin_y: 50,
            width_pt: 800,
            height_pt: 600,
            physical_origin_x: 100,
            physical_origin_y: 50,
            physical_width: 800,
            physical_height: 600,
            scale_factor: 1.0,
            input_space: InputCoordSpace::LogicalPoints,
        };
        let candidates = vec![ActionCandidate {
            id: "a11y:node-42".to_string(),
            action: CandidateAction::Click { x: 120.0, y: 70.0 },
            source: CandidateSource::A11y,
            role: Some("textfield".to_string()),
            label: Some("Search".to_string()),
            bbox: Some(BoundingBox {
                x: 110.0,
                y: 60.0,
                width: 100.0,
                height: 30.0,
            }),
            prior_confidence: 1.0,
        }];
        let mut last_editable = None;

        // Left single-click in window-frame (20, 20) -> desktop-global (120, 70) -> A11yInvoke("node-42").
        let res = translate_action_for_background_window(
            Action::Click {
                x: 20,
                y: 20,
                button: "left".to_string(),
                double: false,
                surface: None,
            },
            ExecutionMode::Live,
            false,
            Some(&display),
            &candidates,
            &mut last_editable,
        );
        assert_eq!(
            res,
            BackgroundActionTranslation::Execute(Action::A11yInvoke {
                node_id: "node-42".to_string(),
            })
        );
        assert_eq!(last_editable.as_deref(), Some("node-42"));

        // TypeText without press_enter uses A11ySetValue on last_editable.
        let type_ok = translate_action_for_background_window(
            Action::TypeText {
                text: "hello".to_string(),
                press_enter: false,
            },
            ExecutionMode::Live,
            false,
            Some(&display),
            &candidates,
            &mut last_editable,
        );
        assert_eq!(
            type_ok,
            BackgroundActionTranslation::Execute(Action::A11ySetValue {
                node_id: "node-42".to_string(),
                text: "hello".to_string(),
            })
        );

        // TypeText with press_enter is blocked when allow_focus_fallback == false.
        let type_blocked = translate_action_for_background_window(
            Action::TypeText {
                text: "hello".to_string(),
                press_enter: true,
            },
            ExecutionMode::Live,
            false,
            Some(&display),
            &candidates,
            &mut last_editable,
        );
        assert!(matches!(
            type_blocked,
            BackgroundActionTranslation::Blocked { .. }
        ));

        // Double click & right click are blocked when allow_focus_fallback == false.
        let dbl_blocked = translate_action_for_background_window(
            Action::Click {
                x: 20,
                y: 20,
                button: "left".to_string(),
                double: true,
                surface: None,
            },
            ExecutionMode::Live,
            false,
            Some(&display),
            &candidates,
            &mut last_editable,
        );
        assert!(matches!(
            dbl_blocked,
            BackgroundActionTranslation::Blocked { .. }
        ));

        let right_blocked = translate_action_for_background_window(
            Action::Click {
                x: 20,
                y: 20,
                button: "right".to_string(),
                double: false,
                surface: None,
            },
            ExecutionMode::Live,
            false,
            Some(&display),
            &candidates,
            &mut last_editable,
        );
        assert!(matches!(
            right_blocked,
            BackgroundActionTranslation::Blocked { .. }
        ));

        // Guide mode converts Click into desktop-global Annotate.
        let guide = translate_action_for_background_window(
            Action::Click {
                x: 20,
                y: 20,
                button: "left".to_string(),
                double: false,
                surface: None,
            },
            ExecutionMode::Guide,
            false,
            Some(&display),
            &candidates,
            &mut last_editable,
        );
        assert!(matches!(
            guide,
            BackgroundActionTranslation::Execute(Action::Annotate { x: 120, y: 70, .. })
        ));
    }

    #[tokio::test]
    async fn verify_pinned_window_checks_id_format_close_and_pid_reuse() {
        struct WindowListMockBackend {
            windows: Vec<WindowInfo>,
        }

        impl axp_cu::ScreenCapture for WindowListMockBackend {
            fn capture_screen(
                &self,
            ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::Screenshot>> {
                Box::pin(async {
                    Ok(axp_cu::Screenshot {
                        bytes: Vec::new(),
                        mime_type: "image/jpeg".to_string(),
                        width: Some(4),
                        height: Some(4),
                    })
                })
            }

            fn capture_raw(
                &self,
            ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::RawFrame>>> {
                Box::pin(async { Ok(None) })
            }
        }

        impl axp_cu::InputInjector for WindowListMockBackend {
            fn click(
                &self,
                _x: i32,
                _y: i32,
                _button: axp_cu::ClickButton,
                _double: bool,
            ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
                Box::pin(async {
                    Ok(axp_cu::ExecResult {
                        status: "ok".to_string(),
                        output: String::new(),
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
                Box::pin(async {
                    Ok(axp_cu::ExecResult {
                        status: "ok".to_string(),
                        output: String::new(),
                        error: String::new(),
                        returncode: 0,
                    })
                })
            }

            fn hotkey(
                &self,
                _keys: &[String],
            ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
                Box::pin(async {
                    Ok(axp_cu::ExecResult {
                        status: "ok".to_string(),
                        output: String::new(),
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
                Box::pin(async {
                    Ok(axp_cu::ExecResult {
                        status: "ok".to_string(),
                        output: String::new(),
                        error: String::new(),
                        returncode: 0,
                    })
                })
            }
        }

        impl axp_cu::A11yReader for WindowListMockBackend {
            fn read_a11y(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::A11ySnapshot>> {
                Box::pin(async {
                    Ok(axp_cu::A11ySnapshot {
                        nodes: Vec::new(),
                        truncated: false,
                    })
                })
            }
        }

        impl axp_cu::ShellExecutor for WindowListMockBackend {
            fn exec_shell(
                &self,
                _command: &str,
            ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
                Box::pin(async {
                    Ok(axp_cu::ExecResult {
                        status: "ok".to_string(),
                        output: String::new(),
                        error: String::new(),
                        returncode: 0,
                    })
                })
            }
        }

        impl axp_cu::Clipboard for WindowListMockBackend {
            fn read_clipboard(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<String>>> {
                Box::pin(async { Ok(None) })
            }

            fn write_clipboard(&self, _text: &str) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<()>> {
                Box::pin(async { Ok(()) })
            }
        }

        impl axp_cu::WindowManager for WindowListMockBackend {
            fn list_windows(
                &self,
            ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Vec<axp_cu::WindowInfo>>> {
                let windows = self.windows.clone();
                Box::pin(async move { Ok(windows) })
            }

            fn focus_window<'a>(
                &'a self,
                _id_or_title: &'a str,
            ) -> axp_cu::BoxFuture<'a, axp_cu::CuResult<axp_cu::WindowInfo>> {
                Box::pin(async { Err(axp_cu::CuError::Unsupported("mock".into())) })
            }
        }

        let win = WindowInfo {
            title: "Pinned".into(),
            bounds: None,
            focused: false,
            coord_space: Default::default(),
            window_id: Some("0x10".into()),
            app_name: Some("App".into()),
            pid: Some(4242),
            process_start_time_ms: Some(1_700_000_000_000),
        };
        let backend = DesktopBackend::Mock(Arc::new(WindowListMockBackend {
            windows: vec![win.clone()],
        }));

        // Valid exact match.
        let scope_exact = ExecutionScope::BackgroundWindow {
            window_id: "0x10".into(),
            pid: 4242,
            process_start_time_ms: Some(1_700_000_000_000),
            allow_focus_fallback: false,
        };
        let matched = verify_pinned_window(&backend, &scope_exact)
            .await
            .expect("exact match succeeds");
        assert_eq!(
            matched.as_ref().and_then(|w| w.window_id.as_deref()),
            Some("0x10")
        );

        // Hex/dec ID equivalence match ("16" == "0x10").
        let scope_dec = ExecutionScope::BackgroundWindow {
            window_id: "16".into(),
            pid: 4242,
            process_start_time_ms: Some(1_700_000_000_000),
            allow_focus_fallback: false,
        };
        let matched_dec = verify_pinned_window(&backend, &scope_dec)
            .await
            .expect("hex/dec match succeeds");
        assert_eq!(matched_dec.as_ref().and_then(|w| w.pid), Some(4242));

        // Window closed.
        let empty_backend =
            DesktopBackend::Mock(Arc::new(WindowListMockBackend { windows: vec![] }));
        let err_closed = verify_pinned_window(&empty_backend, &scope_exact)
            .await
            .expect_err("closed window must fail");
        assert!(err_closed.to_string().contains("no longer present"));

        // PID reuse (process_start_time_ms mismatch).
        let scope_reused = ExecutionScope::BackgroundWindow {
            window_id: "0x10".into(),
            pid: 4242,
            process_start_time_ms: Some(1_700_000_999_999),
            allow_focus_fallback: false,
        };
        let err_reuse = verify_pinned_window(&backend, &scope_reused)
            .await
            .expect_err("process_start_time_ms mismatch must fail");
        assert!(
            err_reuse
                .to_string()
                .contains("process_start_time_ms mismatch")
        );
    }

    #[tokio::test]
    async fn demo_backend_background_window_scope_and_capture() {
        let backend = DesktopBackend::Demo;
        let resolved = resolve_background_window_scope(&backend, "nonexistent", false).await;
        assert!(resolved.is_err());
        let ok_scope = resolve_background_window_scope(&backend, "demo-win-1", false).await;
        assert!(ok_scope.is_ok());
        let cap = backend.capture_window("demo-win-1").await;
        assert!(cap.is_ok());
        let a11y = backend.read_a11y_for_window("demo-win-1").await;
        assert!(a11y.is_ok());
    }

    #[test]
    fn normalize_scope_and_monitor_deduplicates_monitors_and_windows() {
        let (scope, mid) = normalize_scope_and_monitor(
            ExecutionScope::Monitors {
                monitor_ids: vec!["m1".into(), "m1".into(), " ".into()],
            },
            None,
        );
        assert_eq!(
            scope,
            ExecutionScope::Monitor {
                monitor_id: "m1".into()
            }
        );
        assert_eq!(mid.as_deref(), Some("m1"));

        let (scope, mid) = normalize_scope_and_monitor(
            ExecutionScope::Monitors {
                monitor_ids: vec!["m2".into(), "m1".into(), "m2".into()],
            },
            None,
        );
        assert_eq!(
            scope,
            ExecutionScope::Monitors {
                monitor_ids: vec!["m2".into(), "m1".into()],
            }
        );
        assert!(mid.is_none());

        let (scope, _) = normalize_scope_and_monitor(
            ExecutionScope::Windows {
                windows: vec![
                    PinnedWindowTarget {
                        window_id: "w1".into(),
                        pid: 100,
                        process_start_time_ms: None,
                    },
                    PinnedWindowTarget {
                        window_id: "W1".into(),
                        pid: 100,
                        process_start_time_ms: None,
                    },
                ],
                allow_focus_fallback: true,
            },
            None,
        );
        assert_eq!(
            scope,
            ExecutionScope::BackgroundWindow {
                window_id: "w1".into(),
                pid: 100,
                process_start_time_ms: None,
                allow_focus_fallback: true,
            }
        );

        let (scope, _) = normalize_scope_and_monitor(
            ExecutionScope::Windows {
                windows: vec![],
                allow_focus_fallback: false,
            },
            None,
        );
        assert_eq!(scope, ExecutionScope::FullDesktop);
    }

    #[test]
    fn multi_window_scope_accurately_clicks_and_switches_between_two_programs() {
        use crate::perception::{
            MultiSurfaceEntry, MultiSurfaceLayout, SurfaceKind, translate_action_from_multi_surface,
        };

        // Window 1 on Left Monitor (1920x1080 at origin 0,0)
        // Window 2 on Right Monitor (2560x1440 at origin 1920,0)
        let make_win = |id: &str, title: &str, x: i32, y: i32, w: u32, h: u32| axp_cu::WindowInfo {
            window_id: Some(id.to_string()),
            title: title.to_string(),
            app_name: Some(title.to_string()),
            pid: Some(100),
            process_start_time_ms: None,
            bounds: Some(axp_cu::Rect {
                x,
                y,
                width: w,
                height: h,
            }),
            coord_space: axp_cu::InputCoordSpace::LogicalPoints,
            focused: false,
        };
        let make_geom = |x: i32, y: i32, w: u32, h: u32| axp_cu::DisplayGeometry {
            origin_x: x,
            origin_y: y,
            width_pt: w,
            height_pt: h,
            scale_factor: 1.0,
            physical_origin_x: x,
            physical_origin_y: y,
            physical_width: w,
            physical_height: h,
            input_space: axp_cu::InputCoordSpace::LogicalPoints,
        };
        let entry_w1 = MultiSurfaceEntry {
            alias: "window_1".to_string(),
            os_id: "win-alpha".to_string(),
            kind: SurfaceKind::Window {
                window: make_win("win-alpha", "Alpha App", 0, 0, 1920, 1080),
                frame_display: Some(make_geom(0, 0, 1920, 1080)),
                monitor_label: Some("Display 1 (Left)".to_string()),
            },
            image_width: 1920,
            image_height: 1080,
            is_active: true,
        };
        let entry_w2 = MultiSurfaceEntry {
            alias: "window_2".to_string(),
            os_id: "win-beta".to_string(),
            kind: SurfaceKind::Window {
                window: make_win("win-beta", "Beta App", 1920, 0, 2560, 1440),
                frame_display: Some(make_geom(1920, 0, 2560, 1440)),
                monitor_label: Some("Display 2 (Right)".to_string()),
            },
            image_width: 2560,
            image_height: 1440,
            is_active: false,
        };
        let layout = MultiSurfaceLayout {
            entries: vec![entry_w1, entry_w2],
            coord_space: axp_cu::InputCoordSpace::LogicalPoints,
        };
        let mut last_acted_surface_id: Option<String> = None;

        // Turn 1: click inside window_1 (default primary surface)
        let a1 = Action::Click {
            x: 100,
            y: 200,
            button: "left".to_string(),
            double: false,
            surface: Some("window_1".to_string()),
        };
        if let Some(sref) = extract_action_surface_ref(&a1)
            && let Some(entry) = layout.resolve(Some(sref))
        {
            last_acted_surface_id = Some(entry.os_id.clone());
        }
        let t1 = translate_action_from_multi_surface(&layout, a1);
        assert_eq!(
            t1,
            Action::Click {
                x: 100,
                y: 200,
                button: "left".to_string(),
                double: false,
                surface: None,
            }
        );
        assert_eq!(last_acted_surface_id.as_deref(), Some("win-alpha"));

        // Turn 2: switch to window_2 on Right Monitor (x offset = 1920)
        let a2 = Action::Click {
            x: 300,
            y: 400,
            button: "left".to_string(),
            double: false,
            surface: Some("window_2".to_string()),
        };
        if let Some(sref) = extract_action_surface_ref(&a2)
            && let Some(entry) = layout.resolve(Some(sref))
        {
            last_acted_surface_id = Some(entry.os_id.clone());
        }
        let t2 = translate_action_from_multi_surface(&layout, a2);
        assert_eq!(
            t2,
            Action::Click {
                x: 2220,
                y: 400,
                button: "left".to_string(),
                double: false,
                surface: None,
            }
        );
        assert_eq!(last_acted_surface_id.as_deref(), Some("win-beta"));

        // Turn 3: switch back to window_1 on Left Monitor
        let a3 = Action::Click {
            x: 50,
            y: 75,
            button: "left".to_string(),
            double: false,
            surface: Some("window_1".to_string()),
        };
        if let Some(sref) = extract_action_surface_ref(&a3)
            && let Some(entry) = layout.resolve(Some(sref))
        {
            last_acted_surface_id = Some(entry.os_id.clone());
        }
        let t3 = translate_action_from_multi_surface(&layout, a3);
        assert_eq!(
            t3,
            Action::Click {
                x: 50,
                y: 75,
                button: "left".to_string(),
                double: false,
                surface: None,
            }
        );
        assert_eq!(last_acted_surface_id.as_deref(), Some("win-alpha"));
    }

    #[test]
    fn unit35a_single_monitor_annotate_secondary_and_negative_origin() {
        let make_annotate = |x, y, to_x, to_y| Action::Annotate {
            id: None,
            shape: crate::action::AnnotationShape::Highlight,
            x,
            y,
            width: Some(40),
            height: Some(20),
            to_x,
            to_y,
            label: None,
            step_number: None,
            ttl_ms: None,
            surface: None,
            to_surface: None,
        };

        // Case 1: Secondary monitor at +1920, 1.0x, native & downscaled 1280x720
        let mon_pos = axp_cu::MonitorInfo {
            id: "2".to_string(),
            name: "Secondary".to_string(),
            is_primary: false,
            geometry: axp_cu::DisplayGeometry {
                origin_x: 1920,
                origin_y: 0,
                width_pt: 1920,
                height_pt: 1080,
                scale_factor: 1.0,
                physical_origin_x: 1920,
                physical_origin_y: 0,
                physical_width: 1920,
                physical_height: 1080,
                input_space: axp_cu::InputCoordSpace::PhysicalPixels,
            },
        };
        let tf_pos = CoordTransform::new(Some(mon_pos.geometry), (1920, 1080));

        if let Action::Annotate {
            x,
            y,
            surface,
            to_surface,
            ..
        } = translate_single_monitor_annotate(
            make_annotate(900, 300, Some(1000), Some(400)),
            &mon_pos,
            1920,
            1080,
        ) {
            assert_eq!(surface.as_deref(), Some("monitor:2"));
            assert_eq!(to_surface.as_deref(), Some("monitor:2"));
            assert_eq!((x, y), (2820, 300));
            let (lx, ly) = tf_pos
                .input_to_overlay_logical(x, y, &mon_pos)
                .expect("overlay logical on mon_pos");
            assert!((lx - 900.0).abs() < 1.0 && (ly - 300.0).abs() < 1.0);
        } else {
            panic!("expected Annotate");
        }

        if let Action::Annotate { x, y, surface, .. } = translate_single_monitor_annotate(
            make_annotate(600, 200, None, None),
            &mon_pos,
            1280,
            720,
        ) {
            assert_eq!(surface.as_deref(), Some("monitor:2"));
            assert_eq!((x, y), (2820, 300));
            let (lx, ly) = tf_pos
                .input_to_overlay_logical(x, y, &mon_pos)
                .expect("overlay logical on mon_pos downscaled");
            assert!((lx - 900.0).abs() < 1.5 && (ly - 300.0).abs() < 1.5);
        } else {
            panic!("expected Annotate");
        }

        // Case 2: Negative-origin monitor at -1920, 1.25x, native & downscaled 1280x720
        let mon_neg = axp_cu::MonitorInfo {
            id: "2".to_string(),
            name: "Left".to_string(),
            is_primary: false,
            geometry: axp_cu::DisplayGeometry {
                origin_x: -1536,
                origin_y: 0,
                width_pt: 1536,
                height_pt: 864,
                scale_factor: 1.25,
                physical_origin_x: -1920,
                physical_origin_y: 0,
                physical_width: 1920,
                physical_height: 1080,
                input_space: axp_cu::InputCoordSpace::PhysicalPixels,
            },
        };
        let tf_neg = CoordTransform::new(Some(mon_neg.geometry), (1920, 1080));

        if let Action::Annotate { x, y, surface, .. } = translate_single_monitor_annotate(
            make_annotate(900, 300, None, None),
            &mon_neg,
            1920,
            1080,
        ) {
            assert_eq!(surface.as_deref(), Some("monitor:2"));
            let (lx, ly) = tf_neg
                .input_to_overlay_logical(x, y, &mon_neg)
                .expect("overlay logical on mon_neg");
            assert!((lx - 720.0).abs() < 2.0 && (ly - 240.0).abs() < 2.0);
        } else {
            panic!("expected Annotate");
        }

        if let Action::Annotate { x, y, surface, .. } = translate_single_monitor_annotate(
            make_annotate(600, 200, None, None),
            &mon_neg,
            1280,
            720,
        ) {
            assert_eq!(surface.as_deref(), Some("monitor:2"));
            let (lx, ly) = tf_neg
                .input_to_overlay_logical(x, y, &mon_neg)
                .expect("overlay logical on mon_neg downscaled");
            assert!((lx - 720.0).abs() < 2.0 && (ly - 240.0).abs() < 2.0);
        } else {
            panic!("expected Annotate");
        }
    }

    #[test]
    fn unit35a_composite_and_multi_surface_preserve_monitor_surface() {
        let mon1 = axp_cu::MonitorInfo {
            id: "1".to_string(),
            name: "Primary".to_string(),
            is_primary: true,
            geometry: axp_cu::DisplayGeometry {
                origin_x: 0,
                origin_y: 0,
                width_pt: 1920,
                height_pt: 1080,
                scale_factor: 1.0,
                physical_origin_x: 0,
                physical_origin_y: 0,
                physical_width: 1920,
                physical_height: 1080,
                input_space: axp_cu::InputCoordSpace::PhysicalPixels,
            },
        };
        let mon2 = axp_cu::MonitorInfo {
            id: "2".to_string(),
            name: "Secondary".to_string(),
            is_primary: false,
            geometry: axp_cu::DisplayGeometry {
                origin_x: 1920,
                origin_y: 0,
                width_pt: 1920,
                height_pt: 1080,
                scale_factor: 1.0,
                physical_origin_x: 1920,
                physical_origin_y: 0,
                physical_width: 1920,
                physical_height: 1080,
                input_space: axp_cu::InputCoordSpace::PhysicalPixels,
            },
        };
        let comp = CompositeMonitorLayout {
            placements: vec![crate::perception::CompositeMonitorPlacement {
                monitor: mon2.clone(),
                dst_x: 0,
                dst_y: 0,
                dst_w: 1920,
                dst_h: 1080,
                scale_x: 1.0,
                scale_y: 1.0,
            }],
            virtual_origin_x: 1920,
            virtual_origin_y: 0,
            composite_width: 1920,
            composite_height: 1080,
        };
        let ann = Action::Annotate {
            id: None,
            shape: crate::action::AnnotationShape::Highlight,
            x: 100,
            y: 100,
            width: None,
            height: None,
            to_x: None,
            to_y: None,
            label: None,
            step_number: None,
            ttl_ms: None,
            surface: Some("monitor_2".to_string()),
            to_surface: None,
        };
        if let Action::Annotate { surface, .. } = comp.composite_annotate_to_desktop_input(&ann) {
            assert_eq!(surface.as_deref(), Some("monitor:2"));
        } else {
            panic!("expected Annotate");
        }

        let msl = MultiSurfaceLayout {
            entries: vec![
                MultiSurfaceEntry {
                    alias: "monitor_1".to_string(),
                    os_id: "1".to_string(),
                    kind: SurfaceKind::Monitor(mon1),
                    image_width: 1920,
                    image_height: 1080,
                    is_active: true,
                },
                MultiSurfaceEntry {
                    alias: "monitor_2".to_string(),
                    os_id: "2".to_string(),
                    kind: SurfaceKind::Monitor(mon2),
                    image_width: 1920,
                    image_height: 1080,
                    is_active: false,
                },
            ],
            coord_space: axp_cu::InputCoordSpace::PhysicalPixels,
        };
        if let Action::Annotate { surface, .. } =
            crate::perception::translate_action_from_multi_surface(&msl, ann)
        {
            assert_eq!(surface.as_deref(), Some("monitor:2"));
        } else {
            panic!("expected Annotate");
        }
    }

    struct MultiMonitorMockBackend {
        monitors: Vec<axp_cu::MonitorInfo>,
        active_win: Option<WindowInfo>,
        a11y_snapshot: A11ySnapshot,
        frame_fill: u8,
        a11y_calls: AtomicUsize,
        focused_calls: AtomicUsize,
    }

    impl MultiMonitorMockBackend {
        fn frame_for(&self, mon: &axp_cu::MonitorInfo) -> axp_cu::RawFrame {
            let w = mon.geometry.physical_width;
            let h = mon.geometry.physical_height;
            axp_cu::RawFrame {
                width: w,
                height: h,
                format: axp_cu::PixelFormat::Rgba8,
                bytes: vec![self.frame_fill; (w * h * 4) as usize],
                display: Some(mon.geometry),
            }
        }
    }

    impl axp_cu::ScreenCapture for MultiMonitorMockBackend {
        fn capture_screen(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::Screenshot>> {
            Box::pin(async {
                Ok(axp_cu::Screenshot {
                    bytes: Vec::new(),
                    mime_type: "image/jpeg".to_string(),
                    width: Some(200),
                    height: Some(100),
                })
            })
        }

        fn capture_raw(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::RawFrame>>> {
            let frame = self.monitors.first().map(|m| self.frame_for(m));
            Box::pin(async move { Ok(frame) })
        }

        fn list_monitors(
            &self,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Vec<axp_cu::MonitorInfo>>> {
            let mons = self.monitors.clone();
            Box::pin(async move { Ok(mons) })
        }

        fn capture_monitor<'a>(
            &'a self,
            _monitor_id: &'a str,
        ) -> axp_cu::BoxFuture<'a, axp_cu::CuResult<axp_cu::Screenshot>> {
            self.capture_screen()
        }

        fn active_window(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<WindowInfo>>> {
            let win = self.active_win.clone();
            Box::pin(async move { Ok(win) })
        }

        fn capture_monitor_raw<'a>(
            &'a self,
            monitor_id: &'a str,
        ) -> axp_cu::BoxFuture<'a, axp_cu::CuResult<Option<axp_cu::RawFrame>>> {
            let frame = self
                .monitors
                .iter()
                .find(|m| m.id == monitor_id)
                .map(|m| self.frame_for(m));
            Box::pin(async move { Ok(frame) })
        }
    }

    impl axp_cu::InputInjector for MultiMonitorMockBackend {
        fn click(
            &self,
            x: i32,
            y: i32,
            _button: axp_cu::ClickButton,
            _double: bool,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async move {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: format!("mock: click ({x}, {y})"),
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
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: String::new(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }

        fn hotkey(
            &self,
            _keys: &[String],
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: String::new(),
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
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: String::new(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }
    }

    impl axp_cu::A11yReader for MultiMonitorMockBackend {
        fn read_a11y(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<A11ySnapshot>> {
            self.a11y_calls.fetch_add(1, Ordering::Relaxed);
            let snap = self.a11y_snapshot.clone();
            Box::pin(async move { Ok(snap) })
        }

        fn focused_node(
            &self,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::A11yNode>>> {
            self.focused_calls.fetch_add(1, Ordering::Relaxed);
            let node = self.a11y_snapshot.focused_node().cloned();
            Box::pin(async move { Ok(node) })
        }
    }

    impl axp_cu::ShellExecutor for MultiMonitorMockBackend {
        fn exec_shell(
            &self,
            _command: &str,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".to_string(),
                    output: String::new(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }
    }

    impl axp_cu::Clipboard for MultiMonitorMockBackend {
        fn read_clipboard(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<String>>> {
            Box::pin(async { Ok(None) })
        }

        fn write_clipboard(&self, _text: &str) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<()>> {
            Box::pin(async { Ok(()) })
        }
    }

    impl axp_cu::WindowManager for MultiMonitorMockBackend {
        fn list_windows(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Vec<WindowInfo>>> {
            let wins = self.active_win.clone().into_iter().collect();
            Box::pin(async move { Ok(wins) })
        }

        fn focus_window<'a>(
            &'a self,
            _id_or_title: &'a str,
        ) -> axp_cu::BoxFuture<'a, axp_cu::CuResult<WindowInfo>> {
            Box::pin(async { Err(axp_cu::CuError::Unsupported("mock".into())) })
        }
    }

    fn test_dual_monitors() -> (axp_cu::MonitorInfo, axp_cu::MonitorInfo) {
        let primary = axp_cu::MonitorInfo {
            id: "mon-primary".into(),
            name: "Primary".into(),
            is_primary: true,
            geometry: axp_cu::DisplayGeometry {
                origin_x: 0,
                origin_y: 0,
                width_pt: 200,
                height_pt: 100,
                physical_origin_x: 0,
                physical_origin_y: 0,
                physical_width: 200,
                physical_height: 100,
                scale_factor: 1.0,
                input_space: axp_cu::InputCoordSpace::LogicalPoints,
            },
        };
        let left = axp_cu::MonitorInfo {
            id: "mon-left".into(),
            name: "Left".into(),
            is_primary: false,
            geometry: axp_cu::DisplayGeometry {
                origin_x: -200,
                origin_y: 0,
                width_pt: 200,
                height_pt: 100,
                physical_origin_x: -200,
                physical_origin_y: 0,
                physical_width: 200,
                physical_height: 100,
                scale_factor: 1.0,
                input_space: axp_cu::InputCoordSpace::LogicalPoints,
            },
        };
        (primary, left)
    }

    #[tokio::test]
    async fn test_observe_multi_monitors_reads_a11y_and_does_not_fail_closed_on_clean_screen() {
        let (primary, left) = test_dual_monitors();
        let backend_impl = Arc::new(MultiMonitorMockBackend {
            monitors: vec![primary, left],
            active_win: Some(WindowInfo {
                title: "Notes".into(),
                bounds: Some(axp_cu::Rect {
                    x: 20,
                    y: 10,
                    width: 140,
                    height: 80,
                }),
                focused: true,
                coord_space: axp_cu::InputCoordSpace::LogicalPoints,
                window_id: Some("w1".into()),
                app_name: Some("Notes".into()),
                pid: Some(10),
                process_start_time_ms: None,
            }),
            a11y_snapshot: A11ySnapshot {
                nodes: vec![axp_cu::A11yNode {
                    role: "button".into(),
                    name: "Save".into(),
                    text: String::new(),
                    x: 40,
                    y: 20,
                    w: 60,
                    h: 24,
                    editable: false,
                    focused: false,
                }],
                truncated: false,
            },
            frame_fill: 240,
            a11y_calls: AtomicUsize::new(0),
            focused_calls: AtomicUsize::new(0),
        });
        let trace_bus = TraceBus::new(64);
        let mut rx = trace_bus.subscribe();
        for mode in [
            crate::config::AllDisplaysMode::Foveated,
            crate::config::AllDisplaysMode::StitchedComposite,
        ] {
            let mut planners = PlannerRegistry::new();
            planners.register(Arc::new(ScriptedPlanner::new(vec![vec![Action::Done {
                summary: "ok".into(),
            }]])));
            let calls_before = backend_impl.a11y_calls.load(Ordering::Relaxed);
            let runner = GlideRunner::with_registries(
                DesktopBackend::Mock(
                    Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>
                ),
                ProviderSpec::parse("scripted:test").unwrap(),
                ExecutionMode::Live,
                Arc::new(planners),
                Arc::new(VoiceRegistry::new()),
            )
            .with_config(RunConfig {
                observe_a11y: true,
                observe_screen: true,
                all_displays_mode: mode,
                ..RunConfig::default()
            })
            .with_scope(ExecutionScope::AllMonitors)
            .with_trace_bus(trace_bus.clone());

            let (obs, count, raw_a11y, compact_a11y, _raw, _ff, _fn, _fpo, a11y_tree_ok, ..) =
                runner
                    .observe(1, &[], None, None, None, None, &ExecutionScope::AllMonitors)
                    .await;
            assert!(a11y_tree_ok, "expected a11y_tree_ok for {mode:?}");
            assert!(
                backend_impl.a11y_calls.load(Ordering::Relaxed) > calls_before,
                "expected read_a11y() to be called for {mode:?}"
            );
            assert!(raw_a11y.is_some());
            assert!(compact_a11y.is_some());
            assert_eq!(count, 1);
            assert!(obs.a11y_json.as_deref().unwrap_or("").contains("Save"));

            let outcome = runner.run("check screen").await.expect("run succeeds");
            assert_eq!(outcome.done_summary.as_deref(), Some("ok"));
            while let Ok(ev) = rx.try_recv() {
                if let TraceEvent::SecureFieldMasked { held_frame, .. } = ev {
                    assert!(!held_frame, "clean screen must not fail closed");
                }
            }
        }
    }

    #[tokio::test]
    async fn test_observe_multi_monitors_masks_secure_field_on_negative_origin_active_monitor() {
        let (primary, left) = test_dual_monitors();
        let backend_impl = Arc::new(MultiMonitorMockBackend {
            monitors: vec![primary, left],
            active_win: Some(WindowInfo {
                title: "Sign In".into(),
                bounds: Some(axp_cu::Rect {
                    x: -180,
                    y: 10,
                    width: 160,
                    height: 80,
                }),
                focused: true,
                coord_space: axp_cu::InputCoordSpace::LogicalPoints,
                window_id: Some("w-left".into()),
                app_name: Some("Browser".into()),
                pid: Some(20),
                process_start_time_ms: None,
            }),
            a11y_snapshot: A11ySnapshot {
                nodes: vec![axp_cu::A11yNode {
                    role: "password".into(),
                    name: "Password".into(),
                    text: "hunter2secret".into(),
                    x: -150,
                    y: 30,
                    w: 60,
                    h: 20,
                    editable: true,
                    focused: true,
                }],
                truncated: false,
            },
            frame_fill: 255,
            a11y_calls: AtomicUsize::new(0),
            focused_calls: AtomicUsize::new(0),
        });
        let trace_bus = TraceBus::new(64);
        let mut rx = trace_bus.subscribe();
        let mut planners = PlannerRegistry::new();
        planners.register(Arc::new(ScriptedPlanner::new(vec![vec![Action::Done {
            summary: "ok".into(),
        }]])));
        let runner = GlideRunner::with_registries(
            DesktopBackend::Mock(Arc::clone(&backend_impl) as Arc<dyn crate::backend::MockBackend>),
            ProviderSpec::parse("scripted:test").unwrap(),
            ExecutionMode::Live,
            Arc::new(planners),
            Arc::new(VoiceRegistry::new()),
        )
        .with_config(RunConfig {
            observe_a11y: true,
            observe_screen: true,
            all_displays_mode: crate::config::AllDisplaysMode::Foveated,
            ..RunConfig::default()
        })
        .with_scope(ExecutionScope::AllMonitors)
        .with_trace_bus(trace_bus);

        let (
            obs,
            _count,
            raw_a11y,
            compact_a11y,
            raw_frame,
            _ff,
            focused_node,
            focused_probe_ok,
            a11y_tree_ok,
            ..,
        ) = runner
            .observe(1, &[], None, None, None, None, &ExecutionScope::AllMonitors)
            .await;
        assert!(a11y_tree_ok);
        assert!(focused_probe_ok);
        assert!(
            !obs.a11y_json
                .as_deref()
                .unwrap_or("")
                .contains("hunter2secret")
        );
        let compact_json = serde_json::to_string(&compact_a11y).unwrap_or_default();
        assert!(!compact_json.contains("hunter2secret"));
        let raw = raw_frame.expect("active negative-origin monitor frame");
        assert_eq!(raw.display.map(|d| d.origin_x), Some(-200));
        let rects = crate::secure_mask::collect_secure_rects_px(
            focused_node.as_ref(),
            raw_a11y.as_ref(),
            &[],
            raw.display.as_ref(),
            Some((raw.width, raw.height)),
        );
        assert!(!rects.is_empty());
        assert!(
            rects.iter().all(|r| *r
                == axp_cu::Rect {
                    x: 50,
                    y: 30,
                    width: 60,
                    height: 20,
                }),
            "must subtract origin (-200) exactly once: -150 - (-200) = 50, got {rects:?}"
        );
        assert_eq!(
            backend_impl.focused_calls.load(Ordering::Relaxed),
            0,
            "must reuse focused node from snapshot without extra RPC"
        );

        let _ = runner.run("inspect login").await.expect("run succeeds");
        let mut saw_mask = false;
        while let Ok(ev) = rx.try_recv() {
            if let TraceEvent::SecureFieldMasked {
                masked_rects,
                held_frame,
                ..
            } = ev
            {
                assert!(!held_frame);
                if masked_rects >= 1 {
                    saw_mask = true;
                }
            }
        }
        assert!(saw_mask, "expected SecureFieldMasked trace event");
    }

    #[tokio::test]
    async fn test_live_scope_override_takes_effect_after_ask_user() {
        type SeenScopes = Arc<std::sync::Mutex<Vec<(Option<String>, usize)>>>;
        struct RecordingPlanner {
            seen: SeenScopes,
            turn: AtomicUsize,
        }

        impl crate::provider::Planner for RecordingPlanner {
            fn id(&self) -> &'static str {
                "recording"
            }

            fn default_model(&self) -> &str {
                "test"
            }

            fn status(&self) -> ProviderStatus {
                ProviderStatus {
                    id: "recording".into(),
                    aliases: vec![],
                    default_model: "test".into(),
                    available: true,
                    source: "test".into(),
                    kind: "local".into(),
                    detail_hint: None,
                }
            }

            fn plan<'a>(
                &'a self,
                _model: &'a str,
                ctx: &'a PlanContext,
            ) -> BoxFuture<'a, GlideResult<Vec<Action>>> {
                let idx = self.turn.fetch_add(1, Ordering::Relaxed);
                if let Ok(mut guard) = self.seen.lock() {
                    guard.push((
                        ctx.observation.primary_surface_id.clone(),
                        ctx.observation.extra_frames.len(),
                    ));
                }
                let actions = if idx == 0 {
                    vec![Action::AskUser {
                        question: "Switch to all monitors?".into(),
                    }]
                } else {
                    vec![Action::Done {
                        summary: "switched".into(),
                    }]
                };
                Box::pin(async move { Ok(actions) })
            }
        }

        struct ScopeMutatingAskUser {
            scope: Arc<std::sync::RwLock<ExecutionScope>>,
        }

        impl AskUserHandler for ScopeMutatingAskUser {
            fn ask_user<'a>(
                &'a self,
                _req: &'a AskUserRequest,
            ) -> axp_cu::BoxFuture<'a, GlideResult<AskUserReply>> {
                *self.scope.write().unwrap() = ExecutionScope::AllMonitors;
                Box::pin(async { Ok(AskUserReply::Reply { text: "yes".into() }) })
            }
        }

        let (primary, left) = test_dual_monitors();
        let backend_impl = Arc::new(MultiMonitorMockBackend {
            monitors: vec![primary, left],
            active_win: Some(WindowInfo {
                title: "Notes".into(),
                bounds: Some(axp_cu::Rect {
                    x: 20,
                    y: 10,
                    width: 140,
                    height: 80,
                }),
                focused: true,
                coord_space: axp_cu::InputCoordSpace::LogicalPoints,
                window_id: Some("w1".into()),
                app_name: Some("Notes".into()),
                pid: Some(10),
                process_start_time_ms: None,
            }),
            a11y_snapshot: A11ySnapshot {
                nodes: Vec::new(),
                truncated: false,
            },
            frame_fill: 200,
            a11y_calls: AtomicUsize::new(0),
            focused_calls: AtomicUsize::new(0),
        });
        let scope_override = Arc::new(std::sync::RwLock::new(ExecutionScope::Monitor {
            monitor_id: "mon-primary".into(),
        }));
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut planners = PlannerRegistry::new();
        planners.register(Arc::new(RecordingPlanner {
            seen: Arc::clone(&seen),
            turn: AtomicUsize::new(0),
        }));
        let runner = GlideRunner::with_registries(
            DesktopBackend::Mock(backend_impl as Arc<dyn crate::backend::MockBackend>),
            ProviderSpec::parse("recording:test").unwrap(),
            ExecutionMode::Live,
            Arc::new(planners),
            Arc::new(VoiceRegistry::new()),
        )
        .with_config(RunConfig {
            observe_a11y: true,
            observe_screen: true,
            all_displays_mode: crate::config::AllDisplaysMode::Foveated,
            monitor_id: Some("mon-primary".into()),
            ..RunConfig::default()
        })
        .with_scope(ExecutionScope::Monitor {
            monitor_id: "mon-primary".into(),
        })
        .with_scope_override(Arc::clone(&scope_override))
        .with_ask_user_handler(Arc::new(ScopeMutatingAskUser {
            scope: Arc::clone(&scope_override),
        }));

        assert_eq!(
            runner
                .resolve_active_monitor_id_for(&ExecutionScope::FullDesktop)
                .await,
            None,
            "scope_override must not fall back to stale config.monitor_id on FullDesktop"
        );

        let outcome = runner.run("switch scope").await.expect("run succeeds");
        assert_eq!(outcome.done_summary.as_deref(), Some("switched"));
        let recorded = seen.lock().unwrap().clone();
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0], (None, 0));
        assert_eq!(recorded[1], (Some("display_1".to_string()), 1));
    }

    #[test]
    fn should_skip_followup_vision_enforces_all_eight_guards() {
        let single = ExecutionScope::FullDesktop;
        // Eligible baseline
        assert!(should_skip_followup_vision(
            true,
            2,
            true,
            RecoveryLevel::L0Healthy,
            ExecutionMode::Live,
            &single,
            12,
            false,
            Some(10),
            Some(20),
        ));
        // 1. progressive_perception == false
        assert!(!should_skip_followup_vision(
            false,
            2,
            true,
            RecoveryLevel::L0Healthy,
            ExecutionMode::Live,
            &single,
            12,
            false,
            Some(10),
            Some(20),
        ));
        // 2. turn == 1
        assert!(!should_skip_followup_vision(
            true,
            1,
            true,
            RecoveryLevel::L0Healthy,
            ExecutionMode::Live,
            &single,
            12,
            false,
            Some(10),
            Some(20),
        ));
        // 3. prev_turn_a11y_clean == false (e.g. after Action::Click)
        assert!(!should_skip_followup_vision(
            true,
            2,
            false,
            RecoveryLevel::L0Healthy,
            ExecutionMode::Live,
            &single,
            12,
            false,
            Some(10),
            Some(20),
        ));
        assert!(!is_semantic_text_action(&Action::Click {
            x: 10,
            y: 20,
            button: "left".into(),
            double: false,
            surface: None,
        }));
        assert!(is_semantic_text_action(&Action::A11yInvoke {
            node_id: "btn".into(),
        }));
        // 4. RecoveryLevel::L1Nudge
        assert!(!should_skip_followup_vision(
            true,
            2,
            true,
            RecoveryLevel::L1Nudge,
            ExecutionMode::Live,
            &single,
            12,
            false,
            Some(10),
            Some(20),
        ));
        // 5. ExecutionMode::Guide
        assert!(!should_skip_followup_vision(
            true,
            2,
            true,
            RecoveryLevel::L0Healthy,
            ExecutionMode::Guide,
            &single,
            12,
            false,
            Some(10),
            Some(20),
        ));
        // 6. Multi-target scopes
        assert!(!should_skip_followup_vision(
            true,
            2,
            true,
            RecoveryLevel::L0Healthy,
            ExecutionMode::Live,
            &ExecutionScope::AllMonitors,
            12,
            false,
            Some(10),
            Some(20),
        ));
        assert!(!should_skip_followup_vision(
            true,
            2,
            true,
            RecoveryLevel::L0Healthy,
            ExecutionMode::Live,
            &ExecutionScope::Monitors {
                monitor_ids: vec!["m1".into(), "m2".into()],
            },
            12,
            false,
            Some(10),
            Some(20),
        ));
        assert!(!should_skip_followup_vision(
            true,
            2,
            true,
            RecoveryLevel::L0Healthy,
            ExecutionMode::Live,
            &ExecutionScope::Windows {
                windows: vec![],
                allow_focus_fallback: false,
            },
            12,
            false,
            Some(10),
            Some(20),
        ));
        // 7. Empty or truncated A11y
        assert!(!should_skip_followup_vision(
            true,
            2,
            true,
            RecoveryLevel::L0Healthy,
            ExecutionMode::Live,
            &single,
            0,
            false,
            Some(10),
            Some(20),
        ));
        assert!(!should_skip_followup_vision(
            true,
            2,
            true,
            RecoveryLevel::L0Healthy,
            ExecutionMode::Live,
            &single,
            12,
            true,
            Some(10),
            Some(20),
        ));
        // 8. Missing or unchanged structural hash
        assert!(!should_skip_followup_vision(
            true,
            2,
            true,
            RecoveryLevel::L0Healthy,
            ExecutionMode::Live,
            &single,
            12,
            false,
            None,
            Some(20),
        ));
        assert!(!should_skip_followup_vision(
            true,
            2,
            true,
            RecoveryLevel::L0Healthy,
            ExecutionMode::Live,
            &single,
            12,
            false,
            Some(10),
            None,
        ));
        assert!(!should_skip_followup_vision(
            true,
            2,
            true,
            RecoveryLevel::L0Healthy,
            ExecutionMode::Live,
            &single,
            12,
            false,
            Some(10),
            Some(10),
        ));
    }

    #[test]
    fn summarize_a11y_delta_for_turn_handles_first_unchanged_delta_surface_switch_and_none() {
        let mk_node = |id: &str, name: &str| axp_cu::CompactA11yNode {
            id: id.to_string(),
            role: "button".to_string(),
            name: name.to_string(),
            text: String::new(),
            bounds: [10, 20, 80, 30],
            editable: false,
            focused: false,
        };
        let snap1 = CompactA11ySnapshot {
            truncated: false,
            total_nodes: 3,
            generation: 1,
            nodes: vec![
                mk_node("n1", "Save Document"),
                mk_node("n2", "Cancel Operation"),
                mk_node("n3", "Open Settings"),
            ],
        };
        let mut prev = None;

        // Turn 1: no previous snapshot -> None.
        let out1 = summarize_a11y_delta_for_turn(&mut prev, "win-1", 1, Some(&snap1));
        assert_eq!(out1, None);

        // Turn 2 unchanged -> unchanged summary.
        let out2 = summarize_a11y_delta_for_turn(&mut prev, "win-1", 2, Some(&snap1));
        assert_eq!(out2.as_deref(), Some("A11y delta since turn 1: unchanged"));

        // Turn 3 changed -> counts summary.
        let mut snap3 = snap1.clone();
        snap3.nodes[0].name = "Saved".to_string();
        let out3 = summarize_a11y_delta_for_turn(&mut prev, "win-1", 3, Some(&snap3));
        assert_eq!(
            out3.as_deref(),
            Some("A11y delta since turn 2: +0 added, ~1 changed, -0 removed")
        );

        // Surface switch -> None.
        let out4 = summarize_a11y_delta_for_turn(&mut prev, "win-2", 4, Some(&snap3));
        assert_eq!(out4, None);

        // None clears prev and returns None.
        let out5 = summarize_a11y_delta_for_turn(&mut prev, "win-2", 5, None);
        assert_eq!(out5, None);
        assert!(prev.is_none());
    }

    #[test]
    fn run_config_from_runtime_maps_fields_and_disables_progressive_for_cloud() {
        let mut rt = crate::config::RuntimeConfig::default();
        rt.execution.max_turns = 12;
        rt.execution.routing_profile = crate::config::RoutingProfile::Cloud;
        rt.execution.progressive_perception = true;
        rt.execution.system1_provider = Some("ollama:qwen".into());
        rt.execution.fallback_provider = Some("gemini:gemini-2.5-flash".into());
        let cfg = RunConfig::from_runtime(
            &rt,
            ExecutionScope::FullDesktop,
            Some("mon-1".into()),
            crate::safety::TrustPolicy::default(),
            crate::session::InputSource::Voice,
        );
        assert_eq!(cfg.max_turns, 12);
        assert_eq!(cfg.monitor_id.as_deref(), Some("mon-1"));
        assert_eq!(cfg.routing_profile, crate::config::RoutingProfile::Cloud);
        assert!(!cfg.progressive_perception);
        assert_eq!(cfg.system1_provider.as_deref(), Some("ollama:qwen"));
        assert_eq!(
            cfg.fallback_provider.as_ref().map(|p| p.provider.as_str()),
            Some("gemini")
        );
        assert_eq!(cfg.input_source, crate::session::InputSource::Voice);
    }

    #[tokio::test]
    async fn routing_profile_local_blocks_remote_provider() {
        let runner = GlideRunner::new(
            DesktopBackend::Demo,
            ProviderSpec {
                provider: "gemini".into(),
                model: Some("gemini-2.5-flash".into()),
            },
            ExecutionMode::Live,
        )
        .with_config(RunConfig {
            routing_profile: crate::config::RoutingProfile::Local,
            ..RunConfig::default()
        });
        let err = runner
            .run("summarize what is on my screen")
            .await
            .expect_err("Local profile must forbid remote cloud planner");
        assert!(matches!(err, GlideError::Blocked(_)));
        assert!(err.to_string().contains("RoutingProfile::Local"));
    }

    #[tokio::test]
    async fn run_cached_ocr_hits_exact_and_reuses_dirty_rects() {
        use axp_cu::reactive::{GroundingError, OcrBox};
        use std::sync::atomic::AtomicUsize;

        struct CountingOcr {
            calls: AtomicUsize,
            text: std::sync::Mutex<String>,
        }
        impl OcrEngine for CountingOcr {
            fn extract_boxes<'a>(
                &'a self,
                _frame: &'a RawFrame,
            ) -> axp_cu::BoxFuture<'a, Result<Vec<OcrBox>, GroundingError>> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                let text = self.text.lock().unwrap_or_else(|e| e.into_inner()).clone();
                Box::pin(async move {
                    Ok(vec![OcrBox {
                        text,
                        bbox: axp_cu::reactive::BoundingBox {
                            x: 10.0,
                            y: 10.0,
                            width: 40.0,
                            height: 20.0,
                        },
                        confidence: 0.95,
                    }])
                })
            }
        }

        let ocr = CountingOcr {
            calls: AtomicUsize::new(0),
            text: std::sync::Mutex::new("Initial".to_string()),
        };
        let cache = std::sync::Mutex::new(crate::perception::OcrResultCache::new(4));
        let frame = RawFrame {
            width: 200,
            height: 200,
            format: axp_cu::PixelFormat::Rgba8,
            bytes: vec![50u8; 200 * 200 * 4],
            display: None,
        };

        // First call misses and invokes OCR once.
        let first = run_cached_ocr(&cache, &ocr, &frame, Vec::new(), 101, Some("w1"), &[]).await;
        assert_eq!(ocr.calls.load(Ordering::Relaxed), 1);
        assert_eq!(first.len(), 1);

        // Identical (frame_hash, window_id) hits exact cache with zero extra OCR calls.
        let second = run_cached_ocr(&cache, &ocr, &frame, Vec::new(), 101, Some("w1"), &[]).await;
        assert_eq!(ocr.calls.load(Ordering::Relaxed), 1);
        assert_eq!(second.len(), 1);

        // Dirty rect outside previous box triggers PartialReuse and preserves "Initial".
        *ocr.text.lock().unwrap_or_else(|e| e.into_inner()) = "Updated".to_string();
        let dirty = [axp_cu::DirtyRect {
            x: 100,
            y: 100,
            width: 60,
            height: 40,
        }];
        let third = run_cached_ocr(&cache, &ocr, &frame, Vec::new(), 102, Some("w1"), &dirty).await;
        assert_eq!(ocr.calls.load(Ordering::Relaxed), 2);
        assert_eq!(third.len(), 2);
        assert!(third.iter().any(|c| c.label.as_deref() == Some("Initial")));
        assert!(third.iter().any(|c| c.label.as_deref() == Some("Updated")));
        assert_eq!(
            cache.lock().unwrap_or_else(|e| e.into_inner()).stats(),
            (1, 1, 1)
        );
    }

    #[test]
    fn zero_copy_masked_frame_flow_preserves_arc_when_unmasked() {
        let raw = Arc::new(RawFrame {
            width: 16,
            height: 16,
            format: axp_cu::PixelFormat::Rgba8,
            bytes: vec![180u8; 16 * 16 * 4],
            display: None,
        });
        let empty = crate::secure_mask::MaskedFrameOverlay::default();
        let reused = empty.mask_arc(&raw);
        assert!(Arc::ptr_eq(&raw, &reused));

        let overlay = crate::secure_mask::MaskedFrameOverlay::from_rects(
            16,
            16,
            &[axp_cu::Rect {
                x: 2,
                y: 2,
                width: 4,
                height: 4,
            }],
            0,
        );
        let masked = overlay.mask_arc(&raw);
        assert!(!Arc::ptr_eq(&raw, &masked));
        assert_eq!(raw.bytes[2 * 16 * 4 + 2 * 4], 180);
        assert_eq!(masked.bytes[2 * 16 * 4 + 2 * 4], 0);
        let jpeg = overlay
            .encode_resized_jpeg(&raw, 16, 80)
            .expect("masked jpeg");
        assert!(!jpeg.bytes.is_empty());
    }

    #[tokio::test]
    async fn run_cached_ocr_matches_extract_and_merge_on_hidpi_negative_origin() {
        use axp_cu::reactive::{GroundingError, OcrBox};

        struct StaticOcr;
        impl OcrEngine for StaticOcr {
            fn extract_boxes<'a>(
                &'a self,
                _frame: &'a RawFrame,
            ) -> axp_cu::BoxFuture<'a, Result<Vec<OcrBox>, GroundingError>> {
                Box::pin(async move {
                    Ok(vec![OcrBox {
                        text: "Submit".to_string(),
                        bbox: axp_cu::reactive::BoundingBox {
                            x: 10.0,
                            y: 20.0,
                            width: 60.0,
                            height: 24.0,
                        },
                        confidence: 0.92,
                    }])
                })
            }
        }

        let display = axp_cu::DisplayGeometry {
            origin_x: -960,
            origin_y: 0,
            width_pt: 960,
            height_pt: 540,
            scale_factor: 2.0,
            physical_origin_x: -1920,
            physical_origin_y: 0,
            physical_width: 1920,
            physical_height: 1080,
            input_space: axp_cu::InputCoordSpace::LogicalPoints,
        };
        let frame = RawFrame {
            width: 320,
            height: 200,
            format: axp_cu::PixelFormat::Rgba8,
            bytes: vec![40u8; 320 * 200 * 4],
            display: Some(display),
        };
        let ocr = StaticOcr;
        let cache = std::sync::Mutex::new(crate::perception::OcrResultCache::new(4));

        // Miss matches extract_and_merge_ocr coordinates identically on HiDPI negative origin.
        let baseline = axp_cu::reactive::extract_and_merge_ocr(&ocr, &frame, Vec::new(), 0.5)
            .await
            .expect("baseline ocr");
        let cached_miss =
            run_cached_ocr(&cache, &ocr, &frame, Vec::new(), 7, Some("sec"), &[]).await;
        assert_eq!(cached_miss.len(), 1);
        assert_eq!(cached_miss[0].bbox, baseline[0].bbox);
        assert_eq!(cached_miss[0].action, baseline[0].action);

        // PartialReuse with dirty rect overlapping the frame-local OCR box replaces stale entry
        // even though output coordinates are shifted to physical_origin_x = -1920.
        let overlapping_dirty = [axp_cu::DirtyRect {
            x: 0,
            y: 0,
            width: 100,
            height: 80,
        }];
        let partial = run_cached_ocr(
            &cache,
            &ocr,
            &frame,
            Vec::new(),
            8,
            Some("sec"),
            &overlapping_dirty,
        )
        .await;
        assert_eq!(partial.len(), 1);
        assert_eq!(partial[0].bbox, baseline[0].bbox);
        assert_eq!(partial[0].action, baseline[0].action);
    }
}
