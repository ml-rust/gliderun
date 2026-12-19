//! Local trajectory memory and System-1 policy helpers built on `axp-cu-reactive 0.7`.
//!
//! Records compact [`TrajectoryRecord`] entries as newline-delimited JSON
//! (`~/.local/share/gliderun/trajectories.jsonl`) without storing raw screen bytes,
//! providing an offline dataset for training or evaluating future non-autoregressive
//! System-1 policies (e.g. JEPA / typed decision models).

use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use axp_cu::reactive::{ActionCandidate, CandidateAction, TrajectoryRecord};

use crate::action::Action;
use crate::error::{GlideError, GlideResult};

/// Returns the default local trajectory log path (`GLIDERUN_TRAJECTORY_LOG` or
/// `~/.local/share/gliderun/trajectories.jsonl`).
#[must_use]
pub fn default_trajectory_path() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("GLIDERUN_TRAJECTORY_LOG") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return Some(
                PathBuf::from(trimmed)
                    .join("gliderun")
                    .join("trajectories.jsonl"),
            );
        }
    }
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        let trimmed = local_app.trim();
        if !trimmed.is_empty() {
            return Some(
                PathBuf::from(trimmed)
                    .join("gliderun")
                    .join("trajectories.jsonl"),
            );
        }
    }
    #[cfg(windows)]
    let home_var = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE"));
    #[cfg(not(windows))]
    let home_var = std::env::var("HOME");
    home_var.ok().map(|home| {
        PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("gliderun")
            .join("trajectories.jsonl")
    })
}

/// Append-only local JSONL logger for [`TrajectoryRecord`] entries.
#[derive(Debug, Clone)]
pub struct TrajectoryLogger {
    path: PathBuf,
}

impl TrajectoryLogger {
    /// Creates a logger writing to `path`.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Creates a logger at [`default_trajectory_path`], if a home/data dir is available.
    #[must_use]
    pub fn default_location() -> Option<Self> {
        default_trajectory_path().map(Self::new)
    }

    /// Returns the underlying JSONL file path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Appends a single [`TrajectoryRecord`] as one JSON line.
    pub fn append(&self, record: &TrajectoryRecord) -> GlideResult<()> {
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|err| {
                GlideError::Trajectory(format!("failed to create trajectory dir: {err}"))
            })?;
        }
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|err| {
                GlideError::Trajectory(format!("failed to open trajectory log: {err}"))
            })?;
        let line =
            serde_json::to_string(record).map_err(|err| GlideError::Trajectory(err.to_string()))?;
        writeln!(file, "{line}").map_err(|err| {
            GlideError::Trajectory(format!("failed to write trajectory record: {err}"))
        })?;
        Ok(())
    }

    /// Reads all valid [`TrajectoryRecord`] lines from the JSONL file.
    pub fn read_all(&self) -> GlideResult<Vec<TrajectoryRecord>> {
        if !self.path.exists() {
            return Ok(Vec::new());
        }
        let file = fs::File::open(&self.path).map_err(|err| {
            GlideError::Trajectory(format!("failed to read trajectory log: {err}"))
        })?;
        let mut out = Vec::new();
        for line in BufReader::new(file).lines() {
            let line = line.map_err(|err| {
                GlideError::Trajectory(format!("failed to read trajectory line: {err}"))
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            out.push(
                serde_json::from_str::<TrajectoryRecord>(trimmed)
                    .map_err(|err| GlideError::Trajectory(err.to_string()))?,
            );
        }
        Ok(out)
    }
}

fn to_input_coords(x: f32, y: f32, display: Option<&axp_cu::DisplayGeometry>) -> (i32, i32) {
    match display {
        Some(d) if d.input_space == axp_cu::InputCoordSpace::LogicalPoints => d.to_input_coords(
            f64::from(x),
            f64::from(y),
            axp_cu::CoordSpace::Physical,
            None,
        ),
        _ => (x.round() as i32, y.round() as i32),
    }
}

/// Converts an `axp-cu-reactive` [`ActionCandidate`] into zero or more Gliderun
/// [`Action`]s, never emitting an empty `Action::TypeText`.
///
/// For [`CandidateAction::Type`]:
/// - Resolves non-empty trimmed text from `text` or `prompt_type_payload`.
/// - Returns `vec![]` when no non-empty text is available.
/// - Emits `[Action::A11ySetValue { node_id, text }]` when `candidate.id` starts
///   with `"a11y:"` and has a non-empty node ID; otherwise focuses `(x, y)` with a
///   left click (scaled for Retina `LogicalPoints`) and types the text.
#[must_use]
pub fn candidate_to_actions_for_display(
    candidate: &ActionCandidate,
    display: Option<&axp_cu::DisplayGeometry>,
    prompt_type_payload: Option<&str>,
) -> Vec<Action> {
    match &candidate.action {
        CandidateAction::Click { x, y } => {
            let (ix, iy) = to_input_coords(*x, *y, display);
            vec![Action::Click {
                x: ix,
                y: iy,
                button: "left".to_string(),
                double: false,
                surface: None,
            }]
        }
        CandidateAction::Type { x, y, text } => {
            let resolved = text
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or_else(|| prompt_type_payload.map(str::trim).filter(|s| !s.is_empty()));
            let Some(resolved_text) = resolved else {
                return Vec::new();
            };
            if let Some(node_id) = candidate
                .id
                .strip_prefix("a11y:")
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                vec![Action::A11ySetValue {
                    node_id: node_id.to_string(),
                    text: resolved_text.to_string(),
                }]
            } else {
                let (ix, iy) = to_input_coords(*x, *y, display);
                vec![
                    Action::Click {
                        x: ix,
                        y: iy,
                        button: "left".to_string(),
                        double: false,
                        surface: None,
                    },
                    Action::TypeText {
                        text: resolved_text.to_string(),
                        press_enter: false,
                    },
                ]
            }
        }
        CandidateAction::Hotkey { keys } => vec![Action::Hotkey { keys: keys.clone() }],
        CandidateAction::Scroll { x, y, dy, .. } => {
            let (ix, iy) = to_input_coords(*x, *y, display);
            vec![Action::Scroll {
                x: ix,
                y: iy,
                clicks: *dy,
                surface: None,
            }]
        }
        CandidateAction::Drag {
            from_x,
            from_y,
            to_x,
            to_y,
        } => {
            let (fx, fy) = to_input_coords(*from_x, *from_y, display);
            let (tx, ty) = to_input_coords(*to_x, *to_y, display);
            vec![Action::Drag {
                from_x: fx,
                from_y: fy,
                to_x: tx,
                to_y: ty,
                button: "left".to_string(),
                duration_ms: 250,
                from_surface: None,
                to_surface: None,
            }]
        }
        CandidateAction::Semantic { .. } => Vec::new(),
    }
}

/// Converts an `axp-cu-reactive` [`ActionCandidate`] into a Gliderun [`Action`],
/// converting physical candidate coordinates into input coordinates when `display`
/// uses [`axp_cu::InputCoordSpace::LogicalPoints`] (e.g. macOS Retina).
#[must_use]
pub fn candidate_to_action_for_display(
    candidate: &ActionCandidate,
    display: Option<&axp_cu::DisplayGeometry>,
) -> Option<Action> {
    match &candidate.action {
        CandidateAction::Click { x, y } => {
            let (ix, iy) = to_input_coords(*x, *y, display);
            Some(Action::Click {
                x: ix,
                y: iy,
                button: "left".to_string(),
                double: false,
                surface: None,
            })
        }
        CandidateAction::Type { text, .. } => {
            let resolved = text.as_deref().map(str::trim).filter(|s| !s.is_empty())?;
            Some(Action::TypeText {
                text: resolved.to_string(),
                press_enter: false,
            })
        }
        CandidateAction::Hotkey { keys } => Some(Action::Hotkey { keys: keys.clone() }),
        CandidateAction::Scroll { x, y, dy, .. } => {
            let (ix, iy) = to_input_coords(*x, *y, display);
            Some(Action::Scroll {
                x: ix,
                y: iy,
                clicks: *dy,
                surface: None,
            })
        }
        CandidateAction::Drag {
            from_x,
            from_y,
            to_x,
            to_y,
        } => {
            let (fx, fy) = to_input_coords(*from_x, *from_y, display);
            let (tx, ty) = to_input_coords(*to_x, *to_y, display);
            Some(Action::Drag {
                from_x: fx,
                from_y: fy,
                to_x: tx,
                to_y: ty,
                button: "left".to_string(),
                duration_ms: 250,
                from_surface: None,
                to_surface: None,
            })
        }
        CandidateAction::Semantic { .. } => None,
    }
}

/// Converts an `axp-cu-reactive` [`ActionCandidate`] into a Gliderun [`Action`].
#[must_use]
pub fn candidate_to_action(candidate: &ActionCandidate) -> Option<Action> {
    candidate_to_action_for_display(candidate, None)
}

#[cfg(test)]
mod tests {
    use axp_cu::reactive::{BoundingBox, CandidateSource, ExecutionTier};

    use super::*;

    #[test]
    fn candidate_to_action_for_display_scales_only_logical_points() {
        let cand = ActionCandidate {
            id: "1".to_string(),
            action: CandidateAction::Click { x: 200.0, y: 400.0 },
            source: CandidateSource::Visual,
            role: Some("button".to_string()),
            label: Some("Save".to_string()),
            bbox: Some(BoundingBox {
                x: 190.0,
                y: 390.0,
                width: 20.0,
                height: 20.0,
            }),
            prior_confidence: 0.9,
        };

        let retina = axp_cu::DisplayGeometry {
            origin_x: 0,
            origin_y: 0,
            width_pt: 1440,
            height_pt: 900,
            physical_origin_x: 0,
            physical_origin_y: 0,
            physical_width: 2880,
            physical_height: 1800,
            scale_factor: 2.0,
            input_space: axp_cu::InputCoordSpace::LogicalPoints,
        };
        assert_eq!(
            candidate_to_action_for_display(&cand, Some(&retina)),
            Some(Action::Click {
                x: 100,
                y: 200,
                button: "left".to_string(),
                double: false,
                surface: None,
            })
        );

        let win_hidpi = axp_cu::DisplayGeometry {
            origin_x: 0,
            origin_y: 0,
            width_pt: 1280,
            height_pt: 720,
            physical_origin_x: 0,
            physical_origin_y: 0,
            physical_width: 1920,
            physical_height: 1080,
            scale_factor: 1.5,
            input_space: axp_cu::InputCoordSpace::PhysicalPixels,
        };
        assert_eq!(
            candidate_to_action_for_display(&cand, Some(&win_hidpi)),
            Some(Action::Click {
                x: 200,
                y: 400,
                button: "left".to_string(),
                double: false,
                surface: None,
            })
        );
    }

    #[test]
    fn trajectory_logger_round_trips_records() {
        let dir = std::env::temp_dir().join(format!("gliderun-traj-{}", std::process::id()));
        let path = dir.join("trajectories.jsonl");
        let _ = fs::remove_file(&path);

        let logger = TrajectoryLogger::new(&path);
        let record = TrajectoryRecord {
            step: 1,
            goal: "Click Save".into(),
            frame_hash: Some(0x1234_5678),
            frame_dims: Some((1280, 720)),
            candidates: vec![ActionCandidate {
                id: "a11y:n1".into(),
                action: CandidateAction::Click { x: 120.0, y: 80.0 },
                source: CandidateSource::A11y,
                role: Some("button".into()),
                label: Some("Save".into()),
                bbox: None,
                prior_confidence: 1.0,
            }],
            chosen_id: Some("a11y:n1".into()),
            tier: ExecutionTier::Tier1Policy,
            escalated: false,
            changed: Some(true),
            changed_ratio: Some(0.15),
            latency_ms: 12,
        };

        logger.append(&record).expect("append trajectory");
        let loaded = logger.read_all().expect("read trajectories");
        assert_eq!(loaded, vec![record]);

        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir(&dir);
    }

    #[test]
    fn converts_click_candidate_to_gliderun_action() {
        let cand = ActionCandidate {
            id: "a11y:btn1".into(),
            action: CandidateAction::Click { x: 412.6, y: 98.2 },
            source: CandidateSource::A11y,
            role: Some("button".into()),
            label: Some("Submit".into()),
            bbox: None,
            prior_confidence: 1.0,
        };
        assert_eq!(
            candidate_to_action(&cand),
            Some(Action::Click {
                x: 413,
                y: 98,
                button: "left".into(),
                double: false,
                surface: None,
            })
        );
    }

    #[test]
    fn candidate_to_actions_for_display_never_emits_empty_type() {
        let empty = ActionCandidate {
            id: "vis:1".into(),
            action: CandidateAction::Type {
                x: 200.0,
                y: 400.0,
                text: None,
            },
            source: CandidateSource::Visual,
            role: Some("textbox".into()),
            label: Some("Search".into()),
            bbox: None,
            prior_confidence: 1.0,
        };
        assert!(candidate_to_actions_for_display(&empty, None, None).is_empty());
        assert!(candidate_to_actions_for_display(&empty, None, Some("   ")).is_empty());
        assert_eq!(candidate_to_action_for_display(&empty, None), None);
        assert_eq!(candidate_to_action(&empty), None);

        let blank = ActionCandidate {
            action: CandidateAction::Type {
                x: 200.0,
                y: 400.0,
                text: Some("   ".into()),
            },
            ..empty.clone()
        };
        assert!(candidate_to_actions_for_display(&blank, None, None).is_empty());
        assert_eq!(candidate_to_action_for_display(&blank, None), None);
        assert_eq!(candidate_to_action(&blank), None);
    }

    #[test]
    fn candidate_to_actions_for_display_a11y_set_value_and_retina_focus_type() {
        let a11y_cand = ActionCandidate {
            id: "a11y:field-7".into(),
            action: CandidateAction::Type {
                x: 200.0,
                y: 400.0,
                text: None,
            },
            source: CandidateSource::A11y,
            role: Some("textbox".into()),
            label: Some("Query".into()),
            bbox: None,
            prior_confidence: 1.0,
        };
        assert_eq!(
            candidate_to_actions_for_display(&a11y_cand, None, Some("  rust  ")),
            vec![Action::A11ySetValue {
                node_id: "field-7".into(),
                text: "rust".into(),
            }]
        );

        let retina = axp_cu::DisplayGeometry {
            origin_x: 0,
            origin_y: 0,
            width_pt: 1440,
            height_pt: 900,
            physical_origin_x: 0,
            physical_origin_y: 0,
            physical_width: 2880,
            physical_height: 1800,
            scale_factor: 2.0,
            input_space: axp_cu::InputCoordSpace::LogicalPoints,
        };
        let visual_cand = ActionCandidate {
            id: "ocr:3".into(),
            action: CandidateAction::Type {
                x: 200.0,
                y: 400.0,
                text: Some("  hello ".into()),
            },
            source: CandidateSource::Visual,
            role: Some("textbox".into()),
            label: Some("Search".into()),
            bbox: None,
            prior_confidence: 0.9,
        };
        assert_eq!(
            candidate_to_actions_for_display(&visual_cand, Some(&retina), None),
            vec![
                Action::Click {
                    x: 100,
                    y: 200,
                    button: "left".into(),
                    double: false,
                    surface: None,
                },
                Action::TypeText {
                    text: "hello".into(),
                    press_enter: false,
                },
            ]
        );
    }
}
