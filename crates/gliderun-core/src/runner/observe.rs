//! Screen observation, multi-monitor/window compositing, background translation, and settle helpers.

use std::sync::Arc;
use std::time::Instant;

use axp_cu::reactive::{ActionCandidate, CandidateAction, CandidateSource};
use axp_cu::{
    A11yFilter, A11yReader, A11ySnapshot, CompactA11ySnapshot, CoordSpace, PostActionCheck,
    RawFrame, ScreenCapture, WindowInfo, WindowManager, compact_a11y_snapshot,
};
use base64::Engine;

use crate::action::{Action, AnnotationShape};
use crate::backend::DesktopBackend;
use crate::config::ActionSpeed;
use crate::error::{GlideError, GlideResult};
use crate::perception::{
    CompositeMonitorLayout, CoordTransform, MultiSurfaceEntry, MultiSurfaceLayout, SurfaceKind,
    classify_relative_position, decode_screenshot_to_raw_frame, stitch_monitors,
};
use crate::provider::{Observation, ObservationFrame, ProviderSpec};
use crate::state::RecoveryLevel;
use crate::trace::{TraceEvent, now_timestamp_ms};

use super::GlideRunner;
use super::config::*;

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

pub(super) fn extract_action_surface_ref(action: &Action) -> Option<&str> {
    match action {
        Action::Click { surface, .. }
        | Action::Scroll { surface, .. }
        | Action::Annotate { surface, .. } => surface.as_deref(),
        Action::Drag { from_surface, .. } => from_surface.as_deref(),
        _ => None,
    }
}

pub(super) fn translate_action_from_composite(
    layout: &CompositeMonitorLayout,
    action: Action,
) -> Action {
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

pub(super) fn scene_surface_key(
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

pub(super) fn a11y_surface_key(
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

pub(super) fn is_editable_a11y_role(role: &str) -> bool {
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
        Action::AxpInvoke {
            app_id,
            capability,
            operation,
            params,
        } => BackgroundActionTranslation::Execute(Action::AxpInvoke {
            app_id,
            capability,
            operation,
            params,
        }),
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

impl GlideRunner {
    pub(super) fn monitor_bounds_in_coord_space(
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

    pub(super) async fn resolve_active_monitor_id_for(
        &self,
        turn_scope: &ExecutionScope,
    ) -> Option<String> {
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

    pub(super) async fn guarded_capture_raw(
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

    pub(super) fn encode_b64_jpeg(
        raw: &RawFrame,
        max_dim: u32,
        quality: u8,
    ) -> Option<(String, u32, u32)> {
        let encoded = axp_cu::encode_resized_jpeg(raw, max_dim, quality).ok()?;
        let b64 = base64::engine::general_purpose::STANDARD.encode(&encoded.bytes);
        Some((b64, encoded.width, encoded.height))
    }

    pub(super) fn is_sensitive_window(win: &axp_cu::WindowInfo) -> bool {
        crate::secure_mask::contains_sensitive_surface_token(&win.title)
            || win
                .app_name
                .as_deref()
                .is_some_and(crate::secure_mask::contains_sensitive_surface_token)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rect_intersection(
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

    pub(super) async fn observe_multi_monitors(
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

    pub(super) async fn read_foreground_a11y_and_focus(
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

    pub(super) async fn observe_multi_windows(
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
    pub(super) async fn observe(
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

pub(super) fn fnv1a_hash(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

pub(super) fn image_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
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

pub(super) fn is_mutating_action(action: &Action) -> bool {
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

pub(super) fn convert_tier1_for_guide(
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
            | Action::Done { .. }
            | Action::AxpInvoke { .. } => converted.push(action),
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

pub(super) fn is_semantic_text_action(action: &Action) -> bool {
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
pub(super) fn should_skip_followup_vision(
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

pub(super) fn title_app_suffix(title: &str) -> &str {
    title.rsplit_once(" - ").map_or(title, |(_, suffix)| suffix)
}

pub(super) fn window_identity_changed(a: &axp_cu::WindowInfo, b: &axp_cu::WindowInfo) -> bool {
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
